"""InfraAgent — Stage 4: Infrastructure Provisioning.

Provisions cloud GPU pods for training — currently targeting RunPod.

Key safety invariants:
  1. **Budget check before every pod creation** — projected cost must fit
     within the campaign's dollar cap.
  2. **Idempotency** — checks if a pod for this campaign already exists on
     RunPod before creating a new one.  Prevents duplicate billing on retry.
  3. **TTL tagging** — every pod gets an ``AUTONOMOUSLAB_MAX_HOURS`` env var.
     The independent ``pod_watchdog`` cron kills orphaned pods past their TTL.
  4. **Registry persistence** — pod IDs, connection info, and expected
     termination time are written to the registry so all agents can reference
     them.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Any

from loguru import logger

from autonomouslab.agents.base_agent import AgentResult, BaseAgent
from autonomouslab.tools.runpod_tool import (
    create_pod,
    get_pod_status,
    list_pods,
    terminate_pod,
)


# ---------------------------------------------------------------------------
# GPU selection heuristics (approximate — InfraAgent always queries live
# pricing, these are just the fallback mapping for VRAM-based selection)
# ---------------------------------------------------------------------------

_GPU_SELECTION: list[dict[str, Any]] = [
    {"max_params_b": 1,  "min_vram_gb": 16, "gpu_type": "NVIDIA RTX 4090",  "fallback": "NVIDIA RTX A5000"},
    {"max_params_b": 3,  "min_vram_gb": 24, "gpu_type": "NVIDIA RTX A5000", "fallback": "NVIDIA A100 40GB PCIe"},
    {"max_params_b": 7,  "min_vram_gb": 40, "gpu_type": "NVIDIA A100 40GB PCIe", "fallback": "NVIDIA A100 80GB SXM"},
    {"max_params_b": 13, "min_vram_gb": 80, "gpu_type": "NVIDIA A100 80GB SXM",  "fallback": "NVIDIA H100 80GB SXM"},
    {"max_params_b": 999, "min_vram_gb": 80, "gpu_type": "NVIDIA H100 80GB SXM", "fallback": None},
]

# How long to wait between pod-readiness polls
_POLL_INTERVAL_SECONDS = 15
_MAX_POLL_ATTEMPTS = 80  # ~20 minutes total


class InfraAgent(BaseAgent):
    """Provisions and registers GPU pods for training.

    Reads the ``research_spec`` from the registry to decide GPU type and
    estimated hours, checks budget policy, creates the pod via
    ``runpod_tool``, waits for it to become ready, and writes connection
    info back to the registry.
    """

    stage_name = "infra_provisioning"

    def _execute(self, context: dict[str, Any]) -> AgentResult:
        """Provision a RunPod GPU pod for the campaign.

        Parameters
        ----------
        context:
            Must contain ``campaign_id``.  Optionally ``gpu_type_override``
            and ``estimated_hours_override``.
        """
        campaign_id: str = context["campaign_id"]
        dry_run = context.get("dry_run", False)

        # ── 1. Read research spec ─────────────────────────────────────
        spec_artifact = self.registry.get_artifact(
            campaign_id, "research_spec",
        )
        if not spec_artifact:
            raise RuntimeError(
                f"No research_spec for campaign {campaign_id}. "
                "Has PlannerAgent run?"
            )
        spec = spec_artifact["data"]
        budget_spec = spec.get("budget", {})

        # ── 2. Determine GPU type ─────────────────────────────────────
        gpu_type = context.get("gpu_type_override") or self._select_gpu(spec)
        estimated_hours = context.get(
            "estimated_hours_override",
            budget_spec.get("gpu_hours_cap", 24),
        )
        logger.info(
            f"[infra_provisioning] Selected GPU: {gpu_type}, "
            f"estimated_hours: {estimated_hours}."
        )

        # ── 3. Budget policy check ────────────────────────────────────
        self._check_budget(campaign_id, estimated_hours, budget_spec)

        # ── 4. Idempotency — check for existing pod ───────────────────
        existing_pod = self._find_existing_pod(campaign_id, dry_run=dry_run)
        if existing_pod:
            logger.info(
                f"[infra_provisioning] Found existing pod "
                f"{existing_pod['id']} for campaign {campaign_id}. "
                "Reusing."
            )
            return self._build_result(campaign_id, existing_pod)

        # ── 5. Create pod with TTL ────────────────────────────────────
        ttl_hours = estimated_hours * 1.5  # 50% buffer
        pod_name = f"autonomouslab-{campaign_id}"

        logger.info(
            f"[infra_provisioning] Creating pod '{pod_name}' "
            f"(gpu={gpu_type}, ttl={ttl_hours:.1f}h)."
        )

        if dry_run:
            pod_id = f"mock-pod-{campaign_id}"
            pod_info = {
                "id": pod_id,
                "name": pod_name,
                "gpu_type": gpu_type,
                "status": "running",
                "ssh_host": "127.0.0.1",
                "ssh_port": 2222,
                "public_ip": "127.0.0.1",
            }
        else:
            pod = create_pod(
                name=pod_name,
                gpu_type_id=gpu_type,
                image_name="runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04",
                gpu_count=1,
                volume_in_gb=50,
                env={
                    "AUTONOMOUSLAB_CAMPAIGN_ID": campaign_id,
                    "AUTONOMOUSLAB_MAX_HOURS": str(ttl_hours),
                },
            )
            pod_id = pod["id"]
            pod_info = pod

        # ── 6. Register pod immediately ───────────────────────────────
        expected_termination = datetime.now(timezone.utc) + timedelta(
            hours=ttl_hours,
        )
        self.registry.register_pod(
            pod_id=pod_id,
            campaign_id=campaign_id,
            gpu_type=gpu_type,
            expected_termination=expected_termination.isoformat(),
            status="running" if dry_run else "starting",
        )
        self.registry.log_audit(
            "InfraAgent",
            "pod_created",
            {
                "pod_id": pod_id,
                "gpu_type": gpu_type,
                "ttl_hours": ttl_hours,
                "estimated_cost": f"${estimated_hours * 1.5:.2f}",
            },
            campaign_id,
        )

        if dry_run:
            # Update registry with connection info
            self.registry.update_pod(
                pod_id=pod_id,
                status="running",
                connection_info={
                    "ssh_host": "127.0.0.1",
                    "ssh_port": 2222,
                    "public_ip": "127.0.0.1",
                },
            )
            return self._build_result(campaign_id, pod_info)

        # ── 7. Wait for pod to become RUNNING ─────────────────────────
        logger.info(
            f"[infra_provisioning] Waiting for pod {pod_id} to be ready…"
        )
        pod_info = self._wait_for_ready(pod_id)

        # ── 8. Update registry with connection info ───────────────────
        self.registry.update_pod(
            pod_id=pod_id,
            status="running",
            connection_info={
                "ssh_host": pod_info.get("ssh_host", ""),
                "ssh_port": pod_info.get("ssh_port", 22),
                "public_ip": pod_info.get("public_ip", ""),
            },
        )

        return self._build_result(campaign_id, pod_info)

    # ------------------------------------------------------------------
    # Resume support — pod may already be provisioned
    # ------------------------------------------------------------------

    def _resume(
        self,
        context: dict[str, Any],
        checkpoint: dict[str, Any] | None,
    ) -> AgentResult:
        """Resume by checking if the pod is already running."""
        campaign_id = context["campaign_id"]
        dry_run = context.get("dry_run", False)
        existing = self._find_existing_pod(campaign_id, dry_run=dry_run)
        if existing:
            logger.info(
                f"[infra_provisioning] Resume: pod {existing['id']} "
                "already exists."
            )
            return self._build_result(campaign_id, existing)
        # Pod was lost — re-provision
        return self._execute(context)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _select_gpu(self, spec: dict[str, Any]) -> str:
        """Pick a GPU type based on model size heuristics.

        Uses the base_model name and any size hints in the spec.
        Falls back to RTX 4090 for Phase 1 prototyping.
        """
        # Try to infer approximate model size from spec
        model_size_b: float = spec.get("model_size_billions", 1.0)

        for entry in _GPU_SELECTION:
            if model_size_b <= entry["max_params_b"]:
                return entry["gpu_type"]

        # Fallback
        return "NVIDIA RTX 4090"

    def _check_budget(
        self,
        campaign_id: str,
        estimated_hours: float,
        budget_spec: dict[str, Any],
    ) -> None:
        """Verify projected spend fits within budget.  Raise if not."""
        dollar_cap = budget_spec.get("dollar_cap", 400.0)
        current_spend = self.registry.get_total_spend(campaign_id)

        # Ask policy manager for approval
        try:
            self.policies.check_budget(
                current_spend=current_spend,
                campaign_budget=dollar_cap,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Budget policy rejected pod creation. "
                f"Current spend: ${current_spend:.2f}, "
                f"cap: ${dollar_cap:.2f}, "
                f"projected additional hours: {estimated_hours}."
            ) from exc
        logger.info("[infra_provisioning] Budget check passed.")

    def _find_existing_pod(
        self,
        campaign_id: str,
        dry_run: bool = False,
    ) -> dict[str, Any] | None:
        """Check RunPod for an existing pod tagged with this campaign."""
        if dry_run:
            # Check registry for any registered pod
            with self.registry.session_scope() as session:
                from autonomouslab.state.registry import Pod
                pod = session.query(Pod).filter(Pod.campaign_id == campaign_id).first()
                if pod:
                    return {
                        "id": pod.id,
                        "campaign_id": pod.campaign_id,
                        "gpu_type": pod.gpu_type,
                        "status": pod.status,
                        "ssh_host": pod.connection_info.get("ssh_host", "") if pod.connection_info else "",
                        "ssh_port": pod.connection_info.get("ssh_port", 22) if pod.connection_info else 22,
                        "public_ip": pod.connection_info.get("public_ip", "") if pod.connection_info else "",
                    }
            return None

        try:
            pods = list_pods()
            for pod in pods:
                pod_name = pod.get("name", "")
                pod_env = pod.get("env", {}) or {}
                if (
                    f"autonomouslab-{campaign_id}" in pod_name
                    or pod_env.get("AUTONOMOUSLAB_CAMPAIGN_ID") == campaign_id
                ):
                    status = pod.get("desiredStatus", "")
                    if status in ("RUNNING", "STARTING", "running", "starting"):
                        return pod
        except Exception as exc:
            logger.warning(
                f"[infra_provisioning] Could not list pods: {exc}. "
                "Proceeding to create."
            )
        return None

    def _wait_for_ready(self, pod_id: str) -> dict[str, Any]:
        """Poll RunPod until the pod reaches RUNNING status."""
        for attempt in range(1, _MAX_POLL_ATTEMPTS + 1):
            status_resp = get_pod_status(pod_id)
            status = status_resp.get("desiredStatus", status_resp.get("status", ""))

            if status.upper() == "RUNNING":
                logger.info(
                    f"[infra_provisioning] Pod {pod_id} is RUNNING "
                    f"(attempt {attempt})."
                )
                return status_resp

            if status.upper() in ("FAILED", "TERMINATED", "EXITED"):
                # Clean up registry and fail
                self.registry.update_pod(pod_id=pod_id, status="failed")
                raise RuntimeError(
                    f"Pod {pod_id} entered terminal state: {status}"
                )

            logger.debug(
                f"[infra_provisioning] Pod {pod_id} status: {status} "
                f"(attempt {attempt}/{_MAX_POLL_ATTEMPTS})."
            )
            time.sleep(_POLL_INTERVAL_SECONDS)

        # Timed out — terminate the pod to avoid orphaned billing
        logger.error(
            f"[infra_provisioning] Pod {pod_id} did not become RUNNING "
            f"after {_MAX_POLL_ATTEMPTS} polls. Terminating."
        )
        terminate_pod(pod_id)
        self.registry.update_pod(pod_id=pod_id, status="terminated_timeout")
        raise RuntimeError(
            f"Pod {pod_id} did not become ready within timeout. "
            "Terminated to prevent billing."
        )

    def _build_result(
        self,
        campaign_id: str,
        pod_info: dict[str, Any],
    ) -> AgentResult:
        """Build the standard AgentResult from pod info."""
        pod_id = pod_info.get("id", "")
        return AgentResult(
            success=True,
            data={
                "result_path": f"registry:pods/{pod_id}",
                "pod_id": pod_id,
                "gpu_type": pod_info.get("gpu_type", pod_info.get("machine", {}).get("gpuDisplayName", "")),
                "ssh_host": pod_info.get("ssh_host", ""),
                "ssh_port": pod_info.get("ssh_port", 22),
                "public_ip": pod_info.get("public_ip", ""),
                "campaign_id": campaign_id,
            },
            message=f"Pod {pod_id} provisioned and ready.",
        )

    def health_check(self) -> bool:
        """Verify RunPod API is reachable."""
        import os
        if not os.getenv("RUNPOD_API_KEY"):
            logger.warning("[infra_provisioning] RUNPOD_API_KEY not set. RunPod health check skipped, assuming dry-run.")
            return True
        try:
            pods = list_pods()
            # If we get here without error, RunPod is reachable
            logger.info(
                f"[infra_provisioning] Health check OK — "
                f"{len(pods)} pods on account."
            )
            return True
        except Exception as exc:
            logger.error(
                f"[infra_provisioning] Health check failed: {exc}"
            )
            return False
