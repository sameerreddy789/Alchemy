"""RunPod Tool — GPU pod lifecycle management.

Wraps the ``runpod`` Python SDK so that agents never call RunPod directly.
Every pod is tagged with ``campaign_id``, ``track_id``, and an
``expected_termination`` timestamp so the :pymod:`pod_watchdog` can enforce
the dead-man's-switch guarantee.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any

from dotenv import load_dotenv
from loguru import logger
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

import runpod

# ── Initialisation ──────────────────────────────────────────────────────
load_dotenv()

_API_KEY: str | None = os.getenv("RUNPOD_API_KEY")
if _API_KEY:
    runpod.api_key = _API_KEY
else:
    logger.warning(
        "RUNPOD_API_KEY not set — RunPod tool calls will fail. "
        "Set the key in your .env file."
    )

# Default Docker image for training pods (overridable per call).
_DEFAULT_IMAGE: str = os.getenv(
    "RUNPOD_DEFAULT_IMAGE", "runpod/pytorch:2.2.0-py3.11-cuda12.1.1-devel-ubuntu22.04"
)

# Grace period (minutes) added on top of TTL before the watchdog kills a pod.
_TTL_GRACE_MINUTES: int = int(os.getenv("RUNPOD_TTL_GRACE_MINUTES", "30"))


# ── Retry decorator for transient RunPod API errors ─────────────────────

_runpod_retry = retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type((ConnectionError, TimeoutError, OSError)),
    reraise=True,
)


# ── Public API ──────────────────────────────────────────────────────────

@_runpod_retry
def create_pod(
    name: str,
    gpu_type: str,
    image: str | None = None,
    env: dict[str, str] | None = None,
    ttl_hours: float = 4.0,
    volume_size_gb: int = 50,
    campaign_id: str | None = None,
    track_id: str | None = None,
    cloud_type: str = "ALL",
) -> dict[str, Any]:
    """Create a RunPod GPU pod with a TTL tag.

    Parameters
    ----------
    name:
        Human-readable name for the pod (e.g. ``"train-indictts-track-a"``).
    gpu_type:
        RunPod GPU identifier (e.g. ``"NVIDIA A100 80GB SXM"``).
    image:
        Docker image.  Defaults to ``RUNPOD_DEFAULT_IMAGE`` env var.
    env:
        Environment variables injected into the pod.
    ttl_hours:
        Maximum lifetime in hours.  The pod's ``expected_termination`` label
        is set to ``now + ttl_hours + grace``.
    volume_size_gb:
        Persistent volume size in GB.
    campaign_id:
        AutonomousLab campaign ID — stored as a pod label for filtering.
    track_id:
        Experiment track ID — stored as a pod label.
    cloud_type:
        ``"ALL"``, ``"SECURE"``, or ``"COMMUNITY"`` (spot).

    Returns
    -------
    dict
        Pod info dict as returned by RunPod, enriched with
        ``expected_termination`` ISO-8601 timestamp.
    """
    _ensure_api_key()

    image = image or _DEFAULT_IMAGE
    env = env or {}

    expected_termination = datetime.now(timezone.utc) + timedelta(
        hours=ttl_hours, minutes=_TTL_GRACE_MINUTES
    )
    expected_termination_iso = expected_termination.isoformat()

    # Inject AutonomousLab metadata into pod env so it's visible in the
    # RunPod dashboard and queryable by the watchdog.
    env.update({
        "AUTONOMOUSLAB_CAMPAIGN_ID": campaign_id or "",
        "AUTONOMOUSLAB_TRACK_ID": track_id or "",
        "AUTONOMOUSLAB_EXPECTED_TERMINATION": expected_termination_iso,
        "AUTONOMOUSLAB_TTL_HOURS": str(ttl_hours),
    })

    logger.info(
        f"Creating RunPod pod | name={name} | gpu={gpu_type} | "
        f"image={image} | ttl={ttl_hours}h | volume={volume_size_gb}GB | "
        f"campaign={campaign_id} | track={track_id}"
    )

    pod = runpod.create_pod(
        name=name,
        image_name=image,
        gpu_type_id=gpu_type,
        cloud_type=cloud_type,
        volume_in_gb=volume_size_gb,
        env=env,
    )

    pod_id = pod.get("id", "unknown")
    logger.info(
        f"Pod created | id={pod_id} | "
        f"expected_termination={expected_termination_iso}"
    )

    # Enrich the return dict with our metadata.
    pod["expected_termination"] = expected_termination_iso
    pod["campaign_id"] = campaign_id
    pod["track_id"] = track_id
    return pod


@_runpod_retry
def list_pods(campaign_id: str | None = None) -> list[dict[str, Any]]:
    """List all RunPod pods, optionally filtered by campaign.

    Parameters
    ----------
    campaign_id:
        If provided, only pods whose ``AUTONOMOUSLAB_CAMPAIGN_ID`` env var
        matches are returned.

    Returns
    -------
    list[dict]
        List of pod info dicts.
    """
    _ensure_api_key()
    logger.debug(f"Listing pods (campaign_filter={campaign_id})")

    pods: list[dict[str, Any]] = runpod.get_pods() or []

    if campaign_id is not None:
        filtered: list[dict[str, Any]] = []
        for pod in pods:
            pod_env = _extract_env(pod)
            if pod_env.get("AUTONOMOUSLAB_CAMPAIGN_ID") == campaign_id:
                filtered.append(pod)
        logger.info(
            f"Listed {len(filtered)}/{len(pods)} pods for campaign {campaign_id}"
        )
        return filtered

    logger.info(f"Listed {len(pods)} total pods")
    return pods


@_runpod_retry
def terminate_pod(pod_id: str) -> bool:
    """Terminate a specific pod.

    Returns ``True`` on success, ``False`` if the pod was already gone.
    """
    _ensure_api_key()
    logger.info(f"Terminating pod {pod_id}")
    try:
        runpod.terminate_pod(pod_id)
        logger.info(f"Pod {pod_id} terminated successfully")
        return True
    except Exception as exc:
        # RunPod raises if the pod is already terminated / not found.
        err_msg = str(exc).lower()
        if "not found" in err_msg or "already" in err_msg:
            logger.warning(f"Pod {pod_id} already gone: {exc}")
            return False
        raise


@_runpod_retry
def get_pod_status(pod_id: str) -> dict[str, Any]:
    """Get current status and metadata for a specific pod.

    Returns
    -------
    dict
        Pod info dict including ``desiredStatus``, ``runtime``, GPU info,
        etc.  Returns ``{"id": pod_id, "status": "not_found"}`` if the
        pod no longer exists.
    """
    _ensure_api_key()
    logger.debug(f"Getting status for pod {pod_id}")
    try:
        pod = runpod.get_pod(pod_id)
        if pod is None:
            logger.warning(f"Pod {pod_id} not found")
            return {"id": pod_id, "status": "not_found"}
        logger.debug(
            f"Pod {pod_id} status: {pod.get('desiredStatus', 'unknown')}"
        )
        return pod
    except Exception as exc:
        logger.warning(f"Could not fetch pod {pod_id}: {exc}")
        return {"id": pod_id, "status": "error", "error": str(exc)}


@_runpod_retry
def get_gpu_types() -> list[dict[str, Any]]:
    """Get available GPU types with current live pricing.

    Returns
    -------
    list[dict]
        Each dict contains at least ``id``, ``displayName``,
        ``memoryInGb``, ``securePrice`` (on-demand), ``communityPrice``
        (spot), and ``availableCount``.

    .. note::
        Never hard-code GPU prices — always use this function so the
        ``InfraAgent`` makes provisioning decisions on live pricing.
    """
    _ensure_api_key()
    logger.debug("Fetching GPU types and pricing from RunPod")

    gpus_raw: list[dict[str, Any]] = runpod.get_gpus() or []

    gpus: list[dict[str, Any]] = []
    for g in gpus_raw:
        gpus.append({
            "id": g.get("id", ""),
            "display_name": g.get("displayName", g.get("id", "")),
            "memory_gb": g.get("memoryInGb", 0),
            "secure_price": g.get("securePrice", None),
            "community_price": g.get("communityPrice", None),
            "secure_available": g.get("secureCloud", {}).get("available", False) if isinstance(g.get("secureCloud"), dict) else False,
            "community_available": g.get("communityCloud", {}).get("available", False) if isinstance(g.get("communityCloud"), dict) else False,
        })

    logger.info(f"Fetched {len(gpus)} GPU types from RunPod")
    return gpus


# ── Internal helpers ────────────────────────────────────────────────────

def _ensure_api_key() -> None:
    """Raise eagerly if the API key is missing."""
    if not runpod.api_key:
        raise RuntimeError(
            "RUNPOD_API_KEY is not set.  "
            "Add it to your .env file or export it before running."
        )


def _extract_env(pod: dict[str, Any]) -> dict[str, str]:
    """Extract the environment-variable dict from a pod info structure.

    RunPod returns env as either a dict or a list of ``{"key": ..., "value": ...}``
    dicts depending on SDK version.
    """
    env_raw = pod.get("env", {})
    if isinstance(env_raw, dict):
        return env_raw
    if isinstance(env_raw, list):
        return {
            item.get("key", ""): item.get("value", "")
            for item in env_raw
            if isinstance(item, dict)
        }
    return {}
