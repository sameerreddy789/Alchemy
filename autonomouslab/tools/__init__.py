"""autonomouslab.tools — Unified tool wrappers for all external APIs.

Every external API interaction in AutonomousLab goes through one of these
tool modules.  Agents NEVER call external APIs directly — they import from
here.  Each wrapper handles retries, structured logging, cost tracking, and
error normalisation so that agent code stays clean and focused on decisions.
"""
from __future__ import annotations

# ── LLM ─────────────────────────────────────────────────────────────────
from autonomouslab.tools.llm_tool import llm_call, get_total_llm_cost

# ── RunPod GPU infrastructure ───────────────────────────────────────────
from autonomouslab.tools.runpod_tool import (
    create_pod,
    list_pods,
    terminate_pod,
    get_pod_status,
    get_gpu_types,
)

# ── HuggingFace Hub ─────────────────────────────────────────────────────
from autonomouslab.tools.hf_tool import (
    search_models,
    search_datasets,
    push_model,
    download_model,
)

# ── SSH / SFTP ──────────────────────────────────────────────────────────
from autonomouslab.tools.ssh_tool import (
    run_command,
    upload_file,
    download_file,
    tail_log,
)

# ── Notifications & human gates ─────────────────────────────────────────
from autonomouslab.tools.notify_tool import (
    send_notification,
    send_gate_notification,
    wait_for_approval,
)

# ── arXiv paper search ──────────────────────────────────────────────────
from autonomouslab.tools.arxiv_tool import search_papers

# ── Weights & Biases experiment tracking ────────────────────────────────
from autonomouslab.tools.wandb_tool import (
    init_run,
    log_metrics,
    finish_run,
    get_run_summary,
)

__all__ = [
    # LLM
    "llm_call",
    "get_total_llm_cost",
    # RunPod
    "create_pod",
    "list_pods",
    "terminate_pod",
    "get_pod_status",
    "get_gpu_types",
    # HuggingFace
    "search_models",
    "search_datasets",
    "push_model",
    "download_model",
    # SSH
    "run_command",
    "upload_file",
    "download_file",
    "tail_log",
    # Notifications
    "send_notification",
    "send_gate_notification",
    "wait_for_approval",
    # arXiv
    "search_papers",
    # W&B
    "init_run",
    "log_metrics",
    "finish_run",
    "get_run_summary",
]
