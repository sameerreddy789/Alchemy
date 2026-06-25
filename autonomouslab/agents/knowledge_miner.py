"""KnowledgeMinerAgent — Stage 2: Knowledge Mining.

Systematically searches every relevant source for existing fine-tunes,
training recipes, datasets, and known pitfalls — *before any GPU is touched*.

Search targets:
  1. HuggingFace Hub — existing fine-tunes of the base model, configs, metrics
  2. HuggingFace Hub — datasets matching target languages + domain
  3. arXiv — papers about the base model family
  4. LLM synthesis — all findings distilled into ``recipe_library.json``

After completion, raises ``HumanGateRequired("POST_MINING", ...)`` so the
human can review and approve before GPU budget is committed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import BaseModel, Field

from autonomouslab.agents.base_agent import AgentResult, BaseAgent, HumanGateRequired
from autonomouslab.tools.arxiv_tool import search_arxiv
from autonomouslab.tools.hf_tool import search_datasets, search_models
from autonomouslab.tools.llm_tool import llm_call


# ---------------------------------------------------------------------------
# Pydantic data models
# ---------------------------------------------------------------------------

class ExistingFinetune(BaseModel):
    """An existing fine-tune found on HuggingFace Hub."""

    model_id: str = Field(..., description="HF repo id, e.g. 'user/model'.")
    base_model: str = Field("", description="Stated base model.")
    languages: list[str] = Field(default_factory=list)
    downloads: int = Field(0, description="Monthly downloads.")
    metrics: dict[str, Any] = Field(
        default_factory=dict,
        description="Any reported metrics.",
    )
    notes: str = Field("", description="Extracted training notes.")


class TrainingConfig(BaseModel):
    """A training configuration discovered from existing work."""

    source: str = Field(..., description="Where this config was found.")
    learning_rate: float | None = None
    batch_size: int | None = None
    epochs: int | None = None
    lora_rank: int | None = None
    gpu_type: str = ""
    estimated_hours: float | None = None
    notes: str = ""


class DatasetCandidate(BaseModel):
    """A dataset that could be used for training."""

    dataset_id: str = Field(..., description="HF dataset id or URL.")
    languages: list[str] = Field(default_factory=list)
    hours: float | None = Field(None, description="Audio hours (if TTS/ASR).")
    license: str = ""
    quality_tier: str = Field(
        "unknown",
        description="One of: tier1_studio, tier2_community, tier3_webmined, unknown.",
    )
    notes: str = ""


class RecipeLibrary(BaseModel):
    """Consolidated knowledge mined from all sources.

    This is the artefact downstream agents (RecipeDesigner, InfraAgent)
    consume to make informed decisions.
    """

    existing_finetunes: list[ExistingFinetune] = Field(default_factory=list)
    training_configs: list[TrainingConfig] = Field(default_factory=list)
    known_pitfalls: list[str] = Field(
        default_factory=list,
        description="Things NOT to try — lessons from existing work.",
    )
    recommended_tracks: list[str] = Field(
        default_factory=list,
        description="LLM-suggested training strategies.",
    )
    dataset_candidates: list[DatasetCandidate] = Field(default_factory=list)
    arxiv_references: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Relevant papers with id, title, summary.",
    )


# ---------------------------------------------------------------------------
# LLM synthesis prompt
# ---------------------------------------------------------------------------

_SYNTHESIS_SYSTEM = """\
You are a research assistant synthesising knowledge for a model training campaign.

Given:
  - Existing fine-tunes from HuggingFace
  - Dataset candidates
  - arXiv paper summaries

Produce a JSON object with these keys:
  known_pitfalls: list[str]      — things to avoid based on evidence
  recommended_tracks: list[str]  — 3-5 concrete training strategies to try

Be specific and actionable.  Reference actual model/dataset IDs where relevant.
Return ONLY valid JSON.  No markdown fences, no commentary.
"""

_SYNTHESIS_USER = """\
Base model: {base_model}
Project type: {project_type}
Target languages: {languages}

Existing fine-tunes found ({n_finetunes}):
{finetunes_summary}

Dataset candidates found ({n_datasets}):
{datasets_summary}

arXiv papers found ({n_papers}):
{papers_summary}

Synthesise known_pitfalls and recommended_tracks now.
"""


# ---------------------------------------------------------------------------
# Agent implementation
# ---------------------------------------------------------------------------

class KnowledgeMinerAgent(BaseAgent):
    """Mines existing knowledge before GPU spend begins.

    Searches HF Hub for models and datasets, arXiv for papers, then uses
    an LLM to synthesise findings into a ``RecipeLibrary``.  Persists to
    ``state/recipe_library.json`` and the experiment registry.

    **Always raises** ``HumanGateRequired("POST_MINING", ...)`` after
    successful execution so the human can review before training starts.
    """

    stage_name = "knowledge_mining"

    def _execute(self, context: dict[str, Any]) -> AgentResult:
        """Run the full knowledge mining pipeline.

        Parameters
        ----------
        context:
            Must contain ``campaign_id``.  The ``research_spec`` is read
            from the registry (written by PlannerAgent).
        """
        campaign_id: str = context["campaign_id"]

        # ── Load the research spec from the registry ──────────────────
        spec_artifact = self.registry.get_artifact(
            campaign_id, "research_spec",
        )
        if not spec_artifact:
            raise RuntimeError(
                f"No research_spec found for campaign {campaign_id}. "
                "Has PlannerAgent run?"
            )
        spec: dict[str, Any] = spec_artifact["data"]
        base_model: str = spec["base_model"]
        project_type: str = spec["project_type"]
        languages: list[str] = spec.get("target_languages", [])

        logger.info(
            f"[knowledge_mining] Starting for {base_model} "
            f"(langs={languages})."
        )

        # ── 1. Search HF Hub for existing fine-tunes ──────────────────
        logger.info("[knowledge_mining] Searching HF Hub for models…")
        raw_models = search_models(
            query=base_model,
            limit=30,
        )
        existing_finetunes = self._parse_models(raw_models, base_model)
        logger.info(
            f"[knowledge_mining] Found {len(existing_finetunes)} "
            "existing fine-tunes."
        )

        # ── 2. Search HF Hub for datasets ─────────────────────────────
        logger.info("[knowledge_mining] Searching HF Hub for datasets…")
        dataset_queries = [
            f"{base_model} {lang}" for lang in languages
        ] or [base_model]

        all_raw_datasets: list[dict[str, Any]] = []
        for query in dataset_queries:
            hits = search_datasets(query=query, limit=15)
            all_raw_datasets.extend(hits)

        # Deduplicate by dataset_id
        seen_ids: set[str] = set()
        dataset_candidates: list[DatasetCandidate] = []
        for ds in all_raw_datasets:
            ds_id = ds.get("id", ds.get("dataset_id", ""))
            if ds_id and ds_id not in seen_ids:
                seen_ids.add(ds_id)
                dataset_candidates.append(
                    DatasetCandidate(
                        dataset_id=ds_id,
                        languages=ds.get("languages", []),
                        hours=ds.get("hours"),
                        license=ds.get("license", ""),
                        quality_tier=ds.get("quality_tier", "unknown"),
                        notes=ds.get("notes", ""),
                    )
                )
        logger.info(
            f"[knowledge_mining] Found {len(dataset_candidates)} "
            "dataset candidates."
        )

        # ── 3. Search arXiv ───────────────────────────────────────────
        logger.info("[knowledge_mining] Searching arXiv…")
        arxiv_query = f"{base_model} fine-tuning"
        raw_papers = search_arxiv(query=arxiv_query, max_results=15)
        arxiv_references = [
            {
                "id": p.get("id", ""),
                "title": p.get("title", ""),
                "summary": p.get("summary", "")[:500],
                "published": p.get("published", ""),
            }
            for p in raw_papers
        ]
        logger.info(
            f"[knowledge_mining] Found {len(arxiv_references)} "
            "arXiv papers."
        )

        # ── 4. Extract training configs from fine-tune metadata ───────
        training_configs = self._extract_training_configs(
            existing_finetunes,
        )

        # ── 5. LLM synthesis — pitfalls + recommended tracks ─────────
        logger.info("[knowledge_mining] Calling LLM for synthesis…")
        synthesis = self._synthesise(
            base_model=base_model,
            project_type=project_type,
            languages=languages,
            finetunes=existing_finetunes,
            datasets=dataset_candidates,
            papers=arxiv_references,
        )

        # ── 6. Assemble the RecipeLibrary ─────────────────────────────
        recipe = RecipeLibrary(
            existing_finetunes=existing_finetunes,
            training_configs=training_configs,
            known_pitfalls=synthesis.get("known_pitfalls", []),
            recommended_tracks=synthesis.get("recommended_tracks", []),
            dataset_candidates=dataset_candidates,
            arxiv_references=arxiv_references,
        )

        # ── 7. Persist ────────────────────────────────────────────────
        state_dir = Path("state")
        state_dir.mkdir(parents=True, exist_ok=True)
        recipe_path = state_dir / "recipe_library.json"
        recipe_path.write_text(
            recipe.model_dump_json(indent=2),
            encoding="utf-8",
        )
        logger.info(
            f"[knowledge_mining] Wrote recipe library to {recipe_path}."
        )

        self.registry.store_artifact(
            campaign_id=campaign_id,
            artifact_type="recipe_library",
            data=recipe.model_dump(),
            path=str(recipe_path),
        )

        result = AgentResult(
            success=True,
            data={
                "result_path": str(recipe_path),
                "finetunes_found": len(existing_finetunes),
                "datasets_found": len(dataset_candidates),
                "papers_found": len(arxiv_references),
                "recommended_tracks": synthesis.get(
                    "recommended_tracks", [],
                ),
            },
            message=(
                f"Knowledge mining complete: {len(existing_finetunes)} "
                f"fine-tunes, {len(dataset_candidates)} datasets, "
                f"{len(arxiv_references)} papers."
            ),
        )

        # ── 8. Mark completed, THEN raise human gate ──────────────────
        self.registry.set_stage_status(
            self.stage_name,
            campaign_id,
            "completed",
            cached_result_path=str(recipe_path),
        )

        raise HumanGateRequired(
            gate_name="POST_MINING",
            context={
                "campaign_id": campaign_id,
                "finetunes_found": len(existing_finetunes),
                "datasets_found": len(dataset_candidates),
                "papers_found": len(arxiv_references),
                "recommended_tracks": synthesis.get(
                    "recommended_tracks", [],
                ),
                "known_pitfalls": synthesis.get("known_pitfalls", []),
                "recipe_path": str(recipe_path),
            },
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _parse_models(
        self,
        raw_models: list[dict[str, Any]],
        base_model: str,
    ) -> list[ExistingFinetune]:
        """Convert raw HF model search results to typed objects."""
        results: list[ExistingFinetune] = []
        for m in raw_models:
            results.append(
                ExistingFinetune(
                    model_id=m.get("id", m.get("modelId", "")),
                    base_model=m.get("base_model", base_model),
                    languages=m.get("languages", []),
                    downloads=m.get("downloads", 0),
                    metrics=m.get("metrics", {}),
                    notes=m.get("notes", ""),
                )
            )
        return results

    def _extract_training_configs(
        self,
        finetunes: list[ExistingFinetune],
    ) -> list[TrainingConfig]:
        """Best-effort extraction of training configs from fine-tune metadata.

        Most HF model cards don't have structured training config, so we
        extract what we can and note the source.
        """
        configs: list[TrainingConfig] = []
        for ft in finetunes:
            if ft.metrics:
                configs.append(
                    TrainingConfig(
                        source=f"hf:{ft.model_id}",
                        learning_rate=ft.metrics.get("learning_rate"),
                        batch_size=ft.metrics.get("batch_size"),
                        epochs=ft.metrics.get("epochs"),
                        lora_rank=ft.metrics.get("lora_rank"),
                        gpu_type=ft.metrics.get("gpu_type", ""),
                        notes=(
                            f"Extracted from {ft.model_id} metadata."
                        ),
                    )
                )
        return configs

    def _synthesise(
        self,
        *,
        base_model: str,
        project_type: str,
        languages: list[str],
        finetunes: list[ExistingFinetune],
        datasets: list[DatasetCandidate],
        papers: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Ask the LLM to synthesise pitfalls + recommended tracks."""
        finetunes_summary = "\n".join(
            f"  - {ft.model_id} (downloads={ft.downloads}, "
            f"langs={ft.languages})"
            for ft in finetunes[:10]  # Cap for prompt length
        ) or "  (none found)"

        datasets_summary = "\n".join(
            f"  - {ds.dataset_id} (langs={ds.languages}, "
            f"license={ds.license})"
            for ds in datasets[:10]
        ) or "  (none found)"

        papers_summary = "\n".join(
            f"  - [{p['id']}] {p['title']}"
            for p in papers[:10]
        ) or "  (none found)"

        user_prompt = _SYNTHESIS_USER.format(
            base_model=base_model,
            project_type=project_type,
            languages=", ".join(languages) or "not specified",
            n_finetunes=len(finetunes),
            finetunes_summary=finetunes_summary,
            n_datasets=len(datasets),
            datasets_summary=datasets_summary,
            n_papers=len(papers),
            papers_summary=papers_summary,
        )

        raw = llm_call(
            system_prompt=_SYNTHESIS_SYSTEM,
            user_prompt=user_prompt,
            temperature=0.3,
            max_tokens=2048,
        )

        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning(
                "[knowledge_mining] LLM synthesis returned non-JSON. "
                "Using empty pitfalls/tracks."
            )
            return {"known_pitfalls": [], "recommended_tracks": []}

    def health_check(self) -> bool:
        """Verify HF Hub, arXiv, and LLM are reachable."""
        try:
            # Quick HF check
            search_models(query="test", limit=1)
            # Quick arXiv check
            search_arxiv(query="test", max_results=1)
            # Quick LLM check
            resp = llm_call(
                system_prompt="Reply with exactly: ok",
                user_prompt="health check",
                max_tokens=10,
            )
            return "ok" in resp.lower()
        except Exception as exc:
            logger.error(
                f"[knowledge_mining] Health check failed: {exc}"
            )
            return False
