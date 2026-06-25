"""PlannerAgent — Stage 1: Goal Parsing & Scoping.

Takes a plain-language research goal and converts it into a structured
``ResearchSpec`` that every downstream agent consumes.

Pipeline position::

    User goal (text) → PlannerAgent → state/research_spec.json → Registry
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import BaseModel, Field

from autonomouslab.agents.base_agent import AgentResult, BaseAgent
from autonomouslab.tools.llm_tool import llm_call


# ---------------------------------------------------------------------------
# Pydantic data model — the "contract" for all downstream agents
# ---------------------------------------------------------------------------

class OptimizationTargets(BaseModel):
    """What the training campaign should optimize for."""

    primary: str = Field(
        ...,
        description="Primary metric to optimize, e.g. 'wer', 'perplexity'.",
    )
    secondary: list[str] = Field(
        default_factory=list,
        description="Secondary metrics to track.",
    )
    constraints: dict[str, Any] = Field(
        default_factory=dict,
        description="Hard constraints, e.g. {'rtf_max': 0.3}.",
    )


class BudgetSpec(BaseModel):
    """GPU and dollar budget for the campaign."""

    gpu_hours_cap: float = Field(
        80.0,
        description="Maximum GPU-hours across all tracks.",
    )
    dollar_cap: float = Field(
        400.0,
        description="Maximum USD spend for the campaign.",
    )
    preferred_cloud: str = Field(
        "runpod",
        description="Preferred GPU cloud provider.",
    )


class ResearchSpec(BaseModel):
    """Structured research specification produced by the PlannerAgent.

    This is the single source of truth that all downstream agents read to
    understand *what* the campaign intends to do and *within what constraints*.
    """

    schema_version: str = Field(
        "1.0",
        description="Spec schema version — agents must check this.",
    )
    project_type: str = Field(
        ...,
        description="Domain type, e.g. 'tts_finetuning', 'llm_finetuning'.",
    )
    base_model: str = Field(
        ...,
        description="Base model to fine-tune, e.g. 'IndexTTS2'.",
    )
    target_languages: list[str] = Field(
        default_factory=list,
        description="ISO 639-1 language codes, e.g. ['hi', 'te', 'ta'].",
    )
    optimization_targets: OptimizationTargets = Field(
        ...,
        description="What to optimize and hard constraints.",
    )
    budget: BudgetSpec = Field(
        default_factory=BudgetSpec,
        description="GPU and dollar budget.",
    )
    datasets: str | list[str] = Field(
        "auto_discover",
        description="Dataset spec — 'auto_discover' or explicit list.",
    )
    publish_target: str = Field(
        ...,
        description="HuggingFace repo id, e.g. 'org/model-name'.",
    )
    human_gates: list[str] = Field(
        default_factory=lambda: [
            "post_mining",
            "budget_50pct",
            "pre_publish",
        ],
        description="Human-in-the-loop gates to enforce.",
    )


# ---------------------------------------------------------------------------
# System prompt for LLM-based spec generation
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a research planning assistant for AutonomousLab.

Given a plain-language research goal, you must produce a JSON object that
conforms EXACTLY to this schema:

{schema}

Rules:
- schema_version MUST be "1.0"
- project_type must be one of: tts_finetuning, llm_finetuning,
  video_generation, vision, lip_sync
- base_model must be the exact model name the user references
- target_languages should be ISO 639-1 codes (e.g. "hi" for Hindi)
- optimization_targets.primary should be a single metric name
- budget fields should reflect the user's stated budget, or use sensible
  defaults (80 GPU-hours, $400)
- datasets: use "auto_discover" unless the user specifies exact datasets
- publish_target: infer from user goal, or ask for clarification
- human_gates: always include at minimum ["post_mining", "pre_publish"]

Return ONLY valid JSON.  No markdown fences, no commentary.
"""

_USER_PROMPT_TEMPLATE = """\
Research goal:
{goal}

Additional context (if any):
{additional_context}

Generate the research_spec JSON now.
"""


# ---------------------------------------------------------------------------
# Agent implementation
# ---------------------------------------------------------------------------

class PlannerAgent(BaseAgent):
    """Parses a plain-text research goal into a structured ResearchSpec.

    The spec is validated via Pydantic, written to ``state/research_spec.json``,
    and registered in the experiment registry so all downstream agents can
    read it.
    """

    stage_name = "goal_parsing"

    def _execute(self, context: dict[str, Any]) -> AgentResult:
        """Call LLM to generate a ResearchSpec from the user's goal.

        Parameters
        ----------
        context:
            Must contain ``campaign_id`` and ``goal`` (the plain-text
            research objective).  Optionally ``additional_context``.
        """
        campaign_id: str = context["campaign_id"]
        goal: str = context["goal"]
        additional_context: str = context.get("additional_context", "")

        logger.info(
            f"[goal_parsing] Generating research spec for campaign "
            f"{campaign_id}."
        )

        # ── Build prompts ─────────────────────────────────────────────
        schema_json = ResearchSpec.model_json_schema()
        system_prompt = _SYSTEM_PROMPT.format(
            schema=json.dumps(schema_json, indent=2),
        )
        user_prompt = _USER_PROMPT_TEMPLATE.format(
            goal=goal,
            additional_context=additional_context or "None",
        )

        # ── Call LLM ──────────────────────────────────────────────────
        logger.debug("[goal_parsing] Calling LLM for structured spec.")
        raw_response = llm_call(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.2,           # Low temp for structured output
            max_tokens=2048,
        )

        # ── Parse & validate ──────────────────────────────────────────
        try:
            spec_dict = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            logger.error(
                f"[goal_parsing] LLM returned invalid JSON: {exc}"
            )
            raise ValueError(
                f"LLM returned non-JSON response for goal parsing: {exc}"
            ) from exc

        spec = ResearchSpec.model_validate(spec_dict)
        logger.info(
            f"[goal_parsing] Validated ResearchSpec — "
            f"project_type={spec.project_type}, "
            f"base_model={spec.base_model}, "
            f"languages={spec.target_languages}."
        )

        # ── Persist to filesystem ─────────────────────────────────────
        state_dir = Path("state")
        state_dir.mkdir(parents=True, exist_ok=True)
        spec_path = state_dir / "research_spec.json"
        spec_path.write_text(
            spec.model_dump_json(indent=2),
            encoding="utf-8",
        )
        logger.info(f"[goal_parsing] Wrote spec to {spec_path}.")

        # ── Persist to registry ───────────────────────────────────────
        self.registry.store_artifact(
            campaign_id=campaign_id,
            artifact_type="research_spec",
            data=spec.model_dump(),
            path=str(spec_path),
        )

        return AgentResult(
            success=True,
            data={
                "result_path": str(spec_path),
                "spec": spec.model_dump(),
            },
            message=(
                f"Research spec generated: {spec.project_type} / "
                f"{spec.base_model} targeting {spec.target_languages}."
            ),
        )

    def health_check(self) -> bool:
        """Verify the LLM tool is reachable."""
        try:
            response = llm_call(
                system_prompt="Reply with exactly: ok",
                user_prompt="health check",
                max_tokens=10,
            )
            return "ok" in response.lower()
        except Exception as exc:
            logger.error(f"[goal_parsing] Health check failed: {exc}")
            return False
