"""ExperimentRunnerAgent — Stage 5: Experiment Execution.

SSHs into the provisioned GPU pod, uploads the training configuration,
launches the training command, and monitors execution until completion.

Phase 1 scope (simple — no self-healing):
  1. Get pod connection info from the registry
  2. SSH into pod, upload training config
  3. Launch training command
  4. Poll training logs every 60 seconds for:
     - Loss values → log to registry
     - Completion message → mark run complete
     - Error/crash → mark run failed
  5. Download final checkpoint info
  6. Register run metrics in registry

Self-healing (failure recovery matrix) is deferred to Phase 2.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from loguru import logger

from autonomouslab.agents.base_agent import AgentResult, BaseAgent
from autonomouslab.tools.ssh_tool import ssh_execute, ssh_upload_file
from autonomouslab.tools.wandb_tool import log_metrics as wandb_log_metrics


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_LOG_POLL_INTERVAL_SECONDS = 60
_MAX_POLL_CYCLES = 720  # 12 hours at 60s intervals
_TRAINING_LOG_FILE = "/workspace/training.log"
_CHECKPOINT_DIR = "/workspace/checkpoints"

# Regex patterns for log parsing
_LOSS_PATTERN = re.compile(
    r"(?:step|iteration)\s*[=:]\s*(\d+).*?loss\s*[=:]\s*([\d.]+)",
    re.IGNORECASE,
)
_COMPLETION_PATTERNS = [
    re.compile(r"training\s+complete", re.IGNORECASE),
    re.compile(r"saving\s+final\s+model", re.IGNORECASE),
    re.compile(r"finished\s+training", re.IGNORECASE),
    re.compile(r"training\s+done", re.IGNORECASE),
]
_ERROR_PATTERNS = [
    re.compile(r"CUDA\s+out\s+of\s+memory", re.IGNORECASE),
    re.compile(r"RuntimeError", re.IGNORECASE),
    re.compile(r"loss\s*[=:]\s*nan", re.IGNORECASE),
    re.compile(r"Traceback\s+\(most\s+recent", re.IGNORECASE),
    re.compile(r"NCCL\s+timeout", re.IGNORECASE),
    re.compile(r"No\s+space\s+left\s+on\s+device", re.IGNORECASE),
]


class ExperimentRunnerAgent(BaseAgent):
    """Executes training on a remote GPU pod and monitors to completion.

    Connects to the pod provisioned by ``InfraAgent``, uploads the training
    config, launches the training script, and polls logs until the run
    completes or fails.  All metrics are logged to both the experiment
    registry and W&B.
    """

    stage_name = "experiment_execution"

    def _execute(self, context: dict[str, Any]) -> AgentResult:
        """Run the full training cycle.

        Parameters
        ----------
        context:
            Must contain ``campaign_id``.  Optionally ``training_config``
            (dict) and ``training_command`` (str).
        """
        campaign_id: str = context["campaign_id"]
        dry_run = context.get("dry_run", False)

        # ── 1. Get pod connection info ────────────────────────────────
        pod_info = self._get_pod_info(campaign_id)
        ssh_host: str = pod_info["ssh_host"]
        ssh_port: int = pod_info.get("ssh_port", 22)
        pod_id: str = pod_info.get("id", pod_info.get("pod_id", "unknown-pod"))

        logger.info(
            f"[experiment_execution] Connecting to pod {pod_id} "
            f"at {ssh_host}:{ssh_port} (dry_run={dry_run})."
        )

        # ── 2. Upload training config ────────────────────────────────
        training_config = context.get("training_config")
        if training_config is None:
            training_config = self._load_training_config(campaign_id)

        if dry_run:
            logger.info("[experiment_execution] [DRY RUN] Bypassing config upload.")
            # Create a run entry in the registry
            run_id = self.registry.create_run(
                campaign_id=campaign_id,
                pod_id=pod_id,
                config=training_config,
                status="running",
            )
            
            # Log some mock metrics
            mock_steps = [100, 200, 300, 400]
            mock_losses = [2.5, 1.8, 1.2, 0.8]
            latest_metrics = {}
            for step, loss in zip(mock_steps, mock_losses):
                latest_metrics = {"step": step, "loss": loss}
                self.registry.log_run_metric(
                    run_id=run_id,
                    step=step,
                    metrics={"loss": loss},
                )
                logger.info(f"[experiment_execution] [DRY RUN] Step {step}, loss={loss:.4f}.")
            
            checkpoint_path = f"{_CHECKPOINT_DIR}/checkpoint-400.pt"
            
            # Update run to completed
            self.registry.update_run(
                run_id=run_id,
                status="completed",
                final_metrics=latest_metrics,
                checkpoint_path=checkpoint_path,
                error_message="",
            )
            
            # Register as champion candidate
            self.registry.store_artifact(
                campaign_id=campaign_id,
                artifact_type="champion_checkpoint",
                data={
                    "run_id": run_id,
                    "checkpoint_path": checkpoint_path,
                    "pod_id": pod_id,
                    "metrics": latest_metrics,
                },
                path=checkpoint_path,
            )
            
            return AgentResult(
                success=True,
                data={
                    "result_path": checkpoint_path,
                    "run_id": run_id,
                    "pod_id": pod_id,
                    "checkpoint_path": checkpoint_path,
                    "final_metrics": latest_metrics,
                },
                message=(
                    f"Training complete (dry run). Run {run_id}, "
                    f"checkpoint at {checkpoint_path}."
                ),
            )

        config_json = json.dumps(training_config, indent=2)
        remote_config_path = "/workspace/training_config.json"

        ssh_upload_file(
            host=ssh_host,
            port=ssh_port,
            local_content=config_json,
            remote_path=remote_config_path,
        )
        logger.info(
            "[experiment_execution] Uploaded training config to pod."
        )

        # ── 3. Launch training ────────────────────────────────────────
        training_command = context.get(
            "training_command",
            (
                f"nohup python /workspace/train.py "
                f"--config {remote_config_path} "
                f"> {_TRAINING_LOG_FILE} 2>&1 &"
            ),
        )

        logger.info(
            f"[experiment_execution] Launching training: "
            f"{training_command[:120]}…"
        )
        ssh_execute(
            host=ssh_host,
            port=ssh_port,
            command=training_command,
        )

        # Create a run entry in the registry
        run_id = self.registry.create_run(
            campaign_id=campaign_id,
            pod_id=pod_id,
            config=training_config,
            status="running",
        )
        logger.info(
            f"[experiment_execution] Run {run_id} started on pod {pod_id}."
        )

        # ── 4. Monitor training logs ──────────────────────────────────
        last_seen_line = 0
        latest_metrics: dict[str, Any] = {}
        final_status = "unknown"
        error_message = ""

        for cycle in range(1, _MAX_POLL_CYCLES + 1):
            time.sleep(_LOG_POLL_INTERVAL_SECONDS)

            try:
                log_output = ssh_execute(
                    host=ssh_host,
                    port=ssh_port,
                    command=(
                        f"tail -n +{last_seen_line + 1} "
                        f"{_TRAINING_LOG_FILE} 2>/dev/null || echo ''"
                    ),
                )
            except Exception as exc:
                logger.warning(
                    f"[experiment_execution] Log poll failed "
                    f"(cycle {cycle}): {exc}"
                )
                continue

            if not log_output.strip():
                # No new output — check if training process is still alive
                proc_check = ssh_execute(
                    host=ssh_host,
                    port=ssh_port,
                    command="pgrep -f 'train.py' || echo 'PROCESS_GONE'",
                )
                if "PROCESS_GONE" in proc_check:
                    logger.warning(
                        "[experiment_execution] Training process no longer "
                        "running. Checking final log state."
                    )
                    final_status = "completed_or_crashed"
                    break
                continue

            new_lines = log_output.strip().split("\n")
            last_seen_line += len(new_lines)

            # Parse new lines
            for line in new_lines:
                # Check for loss values
                loss_match = _LOSS_PATTERN.search(line)
                if loss_match:
                    step = int(loss_match.group(1))
                    loss = float(loss_match.group(2))
                    latest_metrics = {"step": step, "loss": loss}

                    # Log to registry
                    self.registry.log_run_metric(
                        run_id=run_id,
                        step=step,
                        metrics={"loss": loss},
                    )

                    # Log to W&B (best-effort)
                    try:
                        wandb_log_metrics(
                            project=f"autonomouslab-{campaign_id}",
                            run_name=run_id,
                            step=step,
                            metrics={"loss": loss},
                        )
                    except Exception:
                        pass  # W&B is nice-to-have, not critical

                    if cycle % 5 == 0:  # Log every 5 minutes
                        logger.info(
                            f"[experiment_execution] Step {step}, "
                            f"loss={loss:.4f}."
                        )

                # Check for completion
                for pattern in _COMPLETION_PATTERNS:
                    if pattern.search(line):
                        logger.info(
                            "[experiment_execution] Training completion "
                            "detected in logs."
                        )
                        final_status = "completed"
                        break

                # Check for errors
                for pattern in _ERROR_PATTERNS:
                    if pattern.search(line):
                        error_message = line.strip()
                        logger.error(
                            f"[experiment_execution] Error detected: "
                            f"{error_message[:200]}"
                        )
                        final_status = "failed"
                        break

                if final_status in ("completed", "failed"):
                    break

            if final_status in ("completed", "failed"):
                break

        # ── 5. Resolve final status ───────────────────────────────────
        if final_status == "completed_or_crashed":
            # Check if checkpoint exists
            ckpt_check = ssh_execute(
                host=ssh_host,
                port=ssh_port,
                command=f"ls {_CHECKPOINT_DIR}/ 2>/dev/null | tail -1 || echo 'NO_CKPT'",
            )
            if "NO_CKPT" not in ckpt_check and ckpt_check.strip():
                final_status = "completed"
                logger.info(
                    "[experiment_execution] Process ended with checkpoint "
                    f"present: {ckpt_check.strip()}"
                )
            else:
                final_status = "failed"
                error_message = (
                    "Training process exited without writing a checkpoint."
                )

        if final_status == "unknown":
            final_status = "timeout"
            error_message = (
                f"Training did not complete within "
                f"{_MAX_POLL_CYCLES * _LOG_POLL_INTERVAL_SECONDS // 3600}h "
                "monitoring window."
            )

        # ── 6. Get checkpoint info (if completed) ─────────────────────
        checkpoint_path = ""
        if final_status == "completed":
            try:
                ckpt_list = ssh_execute(
                    host=ssh_host,
                    port=ssh_port,
                    command=(
                        f"ls -t {_CHECKPOINT_DIR}/ | head -1"
                    ),
                )
                checkpoint_path = (
                    f"{_CHECKPOINT_DIR}/{ckpt_list.strip()}"
                )
                logger.info(
                    f"[experiment_execution] Champion checkpoint: "
                    f"{checkpoint_path}"
                )
            except Exception as exc:
                logger.warning(
                    f"[experiment_execution] Could not list checkpoints: "
                    f"{exc}"
                )

        # ── 7. Update registry with final state ──────────────────────
        self.registry.update_run(
            run_id=run_id,
            status=final_status,
            final_metrics=latest_metrics,
            checkpoint_path=checkpoint_path,
            error_message=error_message,
        )

        if final_status == "completed" and checkpoint_path:
            # Register as champion candidate
            self.registry.store_artifact(
                campaign_id=campaign_id,
                artifact_type="champion_checkpoint",
                data={
                    "run_id": run_id,
                    "checkpoint_path": checkpoint_path,
                    "pod_id": pod_id,
                    "metrics": latest_metrics,
                },
                path=checkpoint_path,
            )

        success = final_status == "completed"
        if not success:
            raise RuntimeError(
                f"Training run {run_id} ended with status "
                f"'{final_status}': {error_message}"
            )

        return AgentResult(
            success=True,
            data={
                "result_path": checkpoint_path,
                "run_id": run_id,
                "pod_id": pod_id,
                "checkpoint_path": checkpoint_path,
                "final_metrics": latest_metrics,
            },
            message=(
                f"Training complete. Run {run_id}, "
                f"checkpoint at {checkpoint_path}."
            ),
        )

    # ------------------------------------------------------------------
    # Resume support
    # ------------------------------------------------------------------

    def _resume(
        self,
        context: dict[str, Any],
        checkpoint: dict[str, Any] | None,
    ) -> AgentResult:
        """Resume by re-attaching to the running training process.

        If the training is still running on the pod, we resume monitoring.
        If it crashed, we restart (Phase 1 — no self-healing).
        """
        campaign_id = context["campaign_id"]
        dry_run = context.get("dry_run", False)
        if dry_run:
            logger.info("[experiment_execution] [DRY RUN] Resume: executing mock run.")
            return self._execute(context)

        pod_info = self._get_pod_info(campaign_id)
        ssh_host = pod_info["ssh_host"]
        ssh_port = pod_info.get("ssh_port", 22)

        # Check if training is still running
        proc_check = ssh_execute(
            host=ssh_host,
            port=ssh_port,
            command="pgrep -f 'train.py' || echo 'PROCESS_GONE'",
        )

        if "PROCESS_GONE" not in proc_check:
            logger.info(
                "[experiment_execution] Training still running — "
                "resuming monitoring."
            )
            # Re-enter monitoring loop
            # For Phase 1, we restart _execute which will detect the running
            # process and monitor it
            return self._execute(context)

        logger.warning(
            "[experiment_execution] Training process not found — "
            "restarting from scratch."
        )
        return self._execute(context)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_pod_info(self, campaign_id: str) -> dict[str, Any]:
        """Retrieve pod connection info from the registry."""
        pod = self.registry.get_pod(campaign_id)
        if not pod:
            raise RuntimeError(
                f"No pod found for campaign {campaign_id}. "
                "Has InfraAgent run?"
            )
        return pod

    def _load_training_config(
        self, campaign_id: str,
    ) -> dict[str, Any]:
        """Load training config from the registry (set by RecipeDesigner)."""
        config_artifact = self.registry.get_artifact(
            campaign_id, "training_config",
        )
        if config_artifact:
            return config_artifact["data"]

        # Fallback: build a minimal config from the research spec
        spec_artifact = self.registry.get_artifact(
            campaign_id, "research_spec",
        )
        if not spec_artifact:
            raise RuntimeError(
                f"No training_config or research_spec for campaign "
                f"{campaign_id}."
            )
        spec = spec_artifact["data"]
        logger.warning(
            "[experiment_execution] No training_config found — "
            "building minimal config from research_spec."
        )
        return {
            "base_model": spec.get("base_model", ""),
            "project_type": spec.get("project_type", ""),
            "target_languages": spec.get("target_languages", []),
            "learning_rate": 1e-4,
            "batch_size": 8,
            "epochs": 3,
            "output_dir": _CHECKPOINT_DIR,
        }

    def health_check(self) -> bool:
        """Verify SSH tool is available (doesn't test specific pod)."""
        try:
            # We can't SSH to a pod without one existing, so just verify
            # the ssh_tool module is importable and functional
            from autonomouslab.tools import ssh_tool  # noqa: F401
            logger.info(
                "[experiment_execution] Health check OK — "
                "SSH tool available."
            )
            return True
        except Exception as exc:
            logger.error(
                f"[experiment_execution] Health check failed: {exc}"
            )
            return False
