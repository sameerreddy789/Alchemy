"""Unit tests for agents using mock registries and tools."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch
from autonomouslab.agents.base_agent import AgentResult
from autonomouslab.agents.planner import PlannerAgent
from autonomouslab.agents.knowledge_miner import KnowledgeMinerAgent
from autonomouslab.state.registry import ExperimentRegistry
from autonomouslab.policies.policy_manager import PolicyManager

def test_planner_generates_spec(registry: ExperimentRegistry, policy_manager: PolicyManager) -> None:
    planner = PlannerAgent(registry, policy_manager)
    campaign_id = "test_camp_planner"
    
    # Register Campaign
    registry.create_campaign(campaign_id, "Fine-tune IndexTTS2 on Hindi", "tts", 200.0, 100.0)

    # Mock the LLM call to return a JSON string matching ResearchSpec structure
    mock_spec_json = json.dumps({
        "schema_version": "1.0",
        "project_type": "tts",
        "base_model": "IndexTTS2",
        "target_languages": ["hi"],
        "optimization_targets": {"primary": "wer", "secondary": [], "constraints": {}},
        "budget": {"gpu_hours_cap": 50.0, "dollar_cap": 200.0, "preferred_cloud": "runpod"},
        "datasets": ["ai4bharat/indic-tts-coqui"],
        "publish_target": "huggingface",
        "human_gates": ["POST_MINING", "PRE_PUBLISH"]
    })

    with patch("autonomouslab.agents.planner.llm_call", return_value=mock_spec_json):
        context = {"campaign_id": campaign_id, "goal": "Fine-tune IndexTTS2 on Hindi"}
        result = planner.run(context)
        
        assert result.success is True
        assert "spec" in result.data
        
        # Verify idempotency caching
        cached_result = planner.run(context)
        assert cached_result.success is True
        assert cached_result.data.get("cached") is True

def test_knowledge_miner_mines_recipes(registry: ExperimentRegistry, policy_manager: PolicyManager) -> None:
    miner = KnowledgeMinerAgent(registry, policy_manager)
    campaign_id = "test_camp_miner"
    
    registry.create_campaign(campaign_id, "Fine-tune IndexTTS2 on Hindi", "tts", 200.0, 100.0)
    
    # Setup state
    registry.set_stage_status("goal_parsing", campaign_id, "completed")
    
    # Write a mock research spec to the registry since the agent reads it
    mock_spec = {
        "base_model": "IndexTTS2",
        "project_type": "tts",
        "target_languages": ["hi"]
    }
    registry.store_artifact(campaign_id, "research_spec", mock_spec, "state/research_spec.json")
    
    mock_papers = [{"title": "Survey on TTS", "authors": ["A. B"], "abstract": "Summary", "url": "url", "published_date": "2026", "categories": []}]
    mock_models = [{"modelId": "IndexTTS2-Fine-tune"}]
    mock_datasets = [{"id": "indic-tts-hi"}]
    
    # Mock the LLM call to return a JSON string representing synthesis results
    mock_recipes_json = json.dumps({
        "known_pitfalls": ["Avoid training with high LR"],
        "recommended_tracks": ["Track 1: fine-tune with LoRA"],
        "dataset_candidates": [{"dataset_id": "ai4bharat/indic-tts-coqui", "approved": True}]
    })

    # We patch the tools imported inside knowledge_miner
    with patch("autonomouslab.agents.knowledge_miner.search_arxiv", return_value=mock_papers), \
         patch("autonomouslab.agents.knowledge_miner.search_models", return_value=mock_models), \
         patch("autonomouslab.agents.knowledge_miner.search_datasets", return_value=mock_datasets), \
         patch("autonomouslab.agents.knowledge_miner.llm_call", return_value=mock_recipes_json):
         
        # Since knowledge miner triggers human gate, we mock/catch the gate exception or handle it
        from autonomouslab.agents.base_agent import HumanGateRequired
        context = {"campaign_id": campaign_id, "project_type": "tts"}
        
        try:
            miner.run(context)
            assert False, "Should raise HumanGateRequired"
        except HumanGateRequired as gate:
            assert gate.gate_name == "POST_MINING"
            assert "recipe_path" in gate.context
