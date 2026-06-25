"""Base agent class — the contract every AutonomousLab agent must honour.

Key invariants:
1. **Idempotency**: ``run()`` checks ``stage_status`` before doing anything.
   Completed stages return cached results; in-progress stages attempt resume.
2. **Registry-as-memory**: All results are persisted to ``ExperimentRegistry``.
   Nothing meaningful lives only in process memory.
3. **Policy-first**: Agents access ``self.policies`` and must check constraints
   *before* any expensive external call.
4. **Audit trail**: Every start / complete / fail event is logged via
   ``registry.log_audit`` so there is a full forensic history.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from loguru import logger


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

class AgentResult:
    """Structured result returned from every agent execution."""

    def __init__(
        self,
        success: bool,
        data: dict[str, Any] | None = None,
        message: str = "",
    ) -> None:
        self.success = success
        self.data = data or {}
        self.message = message

    def __repr__(self) -> str:  # noqa: D105
        return (
            f"AgentResult(success={self.success}, "
            f"message={self.message!r}, "
            f"data_keys={list(self.data.keys())})"
        )


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class HumanGateRequired(Exception):
    """Raised when a human-in-the-loop gate condition is met.

    The orchestrator catches this, sends a notification to the configured
    approval channel, and pauses the pipeline until the human responds or
    the timeout policy fires.
    """

    def __init__(self, gate_name: str, context: dict[str, Any]) -> None:
        self.gate_name = gate_name
        self.context = context
        super().__init__(f"Human gate required: {gate_name}")


# ---------------------------------------------------------------------------
# Base agent
# ---------------------------------------------------------------------------

class BaseAgent(ABC):
    """Abstract base class for all AutonomousLab agents.

    Subclasses **must** set ``stage_name`` and implement ``_execute`` and
    ``health_check``.  Optionally override ``_resume`` for agents that
    support mid-stage crash recovery (e.g. ExperimentRunnerAgent).

    Lifecycle::

        caller → agent.run(context)
                    ├─ stage already completed?  → return cached result
                    ├─ stage in_progress?        → _resume(context, checkpoint)
                    └─ stage not started / failed previously?
                         ├─ mark in_progress
                         ├─ _execute(context)
                         ├─ mark completed (or failed on exception)
                         └─ return AgentResult
    """

    stage_name: str = ""  # Override in every subclass

    def __init__(self, registry: Any, policies: Any) -> None:
        """Initialise with the shared registry and policy manager.

        Parameters
        ----------
        registry:
            An ``ExperimentRegistry`` instance — the single source of truth.
        policies:
            A ``PolicyManager`` instance — hard constraints for budgets, data,
            publishing, etc.
        """
        self.registry = registry
        self.policies = policies

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self, context: dict[str, Any]) -> AgentResult:
        """Execute this agent's stage — **idempotent by design**.

        Parameters
        ----------
        context:
            Must contain at least ``campaign_id``.  Additional keys are
            stage-specific (e.g. ``goal`` for PlannerAgent).

        Returns
        -------
        AgentResult
            Always persisted to the registry before being returned.
        """
        campaign_id: str = context["campaign_id"]

        # ── Idempotency check ─────────────────────────────────────────
        stage = self.registry.get_stage(self.stage_name, campaign_id)

        if stage and stage.status == "completed":
            logger.info(
                f"[{self.stage_name}] Already completed for campaign "
                f"{campaign_id} — returning cached result."
            )
            return AgentResult(
                success=True,
                data={"cached": True, "result_path": stage.cached_result_path},
            )

        if stage and stage.status == "in_progress":
            logger.info(
                f"[{self.stage_name}] Found in-progress state for campaign "
                f"{campaign_id} — attempting resume."
            )
            return self._resume(context, stage.progress_checkpoint)

        # ── Fresh execution ───────────────────────────────────────────
        self.registry.set_stage_status(
            self.stage_name, campaign_id, "in_progress",
        )
        self.registry.log_audit(
            self.__class__.__name__,
            f"started_{self.stage_name}",
            {"campaign_id": campaign_id},
            campaign_id,
        )

        try:
            result = self._execute(context)

            self.registry.set_stage_status(
                self.stage_name,
                campaign_id,
                "completed",
                cached_result_path=result.data.get("result_path"),
            )
            self.registry.log_audit(
                self.__class__.__name__,
                f"completed_{self.stage_name}",
                {"success": result.success, "message": result.message},
                campaign_id,
            )
            return result

        except HumanGateRequired:
            # Let the orchestrator handle human gates — do NOT mark as failed.
            raise

        except Exception as exc:
            self.registry.set_stage_status(
                self.stage_name,
                campaign_id,
                "failed",
                error_message=str(exc),
            )
            self.registry.log_audit(
                self.__class__.__name__,
                f"failed_{self.stage_name}",
                {"error": str(exc)},
                campaign_id,
            )
            raise

    # ------------------------------------------------------------------
    # Abstract methods (subclasses must implement)
    # ------------------------------------------------------------------

    @abstractmethod
    def _execute(self, context: dict[str, Any]) -> AgentResult:
        """Run the actual stage logic.

        Must be implemented by every concrete agent.  All results should be
        written to ``self.registry`` *and* returned as an ``AgentResult``.
        """
        ...

    @abstractmethod
    def health_check(self) -> bool:
        """Verify that the agent's required tools and credentials are available.

        Called by the orchestrator at startup before any pipeline execution.
        Return ``True`` if everything is healthy, ``False`` otherwise.
        """
        ...

    # ------------------------------------------------------------------
    # Optional override
    # ------------------------------------------------------------------

    def _resume(
        self,
        context: dict[str, Any],
        checkpoint: dict[str, Any] | None,
    ) -> AgentResult:
        """Resume from a previously saved checkpoint.

        The default implementation restarts from scratch.  Override in agents
        that support mid-stage recovery (e.g. ExperimentRunnerAgent can resume
        from the last training checkpoint).
        """
        logger.warning(
            f"[{self.stage_name}] No resume logic implemented — "
            f"restarting stage from scratch for campaign "
            f"{context['campaign_id']}."
        )
        self.registry.set_stage_status(
            self.stage_name, context["campaign_id"], "in_progress",
        )
        return self._execute(context)
