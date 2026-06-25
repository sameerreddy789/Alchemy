"""Weights & Biases Tool wrapper for logging and tracking experiments."""

from __future__ import annotations

import os
from typing import Any
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

# Track state of current run
_active_run = None
_wandb_disabled = False

def _check_wandb() -> bool:
    """Checks if wandb is installed and credentials are set.
    
    If not, configures it to run in offline/disabled mode.
    """
    global _wandb_disabled
    if _wandb_disabled:
        return False

    try:
        import wandb
        
        # Check API key
        if not os.getenv("WANDB_API_KEY"):
            logger.warning(
                "WANDB_API_KEY not set in environment. "
                "W&B will operate in offline/disabled mode."
            )
            os.environ["WANDB_MODE"] = "offline"
            
        return True
    except ImportError:
        logger.warning(
            "wandb package not installed. "
            "Experiment logging to W&B will be disabled/stubbed."
        )
        _wandb_disabled = True
        return False

def init_run(project: str, name: str, config: dict[str, Any], tags: list[str] | None = None) -> str:
    """Initialize a Weights & Biases run. Returns run ID."""
    global _active_run
    logger.info(f"Initializing W&B run: project={project}, name={name}")

    if not _check_wandb():
        # Stub run ID
        import uuid
        stub_id = f"stub_{uuid.uuid4().hex[:8]}"
        logger.info(f"W&B is disabled. Operating with stub run ID: {stub_id}")
        return stub_id

    try:
        import wandb
        
        # If there's an existing run, finish it first
        if wandb.run:
            wandb.finish()

        run = wandb.init(
            project=project,
            name=name,
            config=config,
            tags=tags or [],
            reinit=True,
        )
        _active_run = run
        logger.success(f"W&B run initialized successfully: {run.id}")
        return run.id
    except Exception as e:
        logger.error(f"Failed to initialize W&B run: {e}")
        # Return stub ID so pipeline doesn't crash
        import uuid
        return f"err_{uuid.uuid4().hex[:8]}"

def log_metrics(metrics: dict[str, Any], step: int | None = None) -> None:
    """Log metrics to the current W&B run."""
    if not _check_wandb():
        logger.debug(f"[Mock W&B Log] step={step}: {metrics}")
        return

    try:
        import wandb
        if wandb.run:
            wandb.log(metrics, step=step)
        else:
            logger.warning("No active W&B run found. Metrics not logged.")
    except Exception as e:
        logger.error(f"Error logging metrics to W&B: {e}")

def finish_run() -> None:
    """Finish the current W&B run."""
    global _active_run
    if not _check_wandb():
        logger.info("Mock W&B run finished.")
        return

    try:
        import wandb
        if wandb.run:
            logger.info(f"Finishing W&B run: {wandb.run.id}")
            wandb.finish()
        _active_run = None
    except Exception as e:
        logger.error(f"Error finishing W&B run: {e}")

def get_run_summary(project: str, run_id: str) -> dict[str, Any]:
    """Get summary metrics for a completed run."""
    logger.info(f"Fetching W&B run summary: project={project}, run_id={run_id}")
    if not _check_wandb():
        # Return mock metrics
        return {
            "loss": 0.15,
            "eval_wer": 4.5,
            "eval_loss": 0.18,
            "gpu_hours": 2.5,
        }

    try:
        import wandb
        api = wandb.Api()
        # Find run
        run_path = f"{api.default_entity}/{project}/{run_id}"
        run = api.run(run_path)
        summary = dict(run.summary)
        logger.success(f"Successfully fetched W&B run summary for {run_id}")
        return summary
    except Exception as e:
        logger.error(f"Failed to fetch W&B run summary: {e}")
        # Return empty dict on error
        return {}
