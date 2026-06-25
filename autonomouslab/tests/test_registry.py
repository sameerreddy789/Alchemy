"""Unit tests for the ExperimentRegistry database state tracking layer."""

from __future__ import annotations

import datetime
from autonomouslab.state.registry import ExperimentRegistry

def test_create_campaign(registry: ExperimentRegistry) -> None:
    campaign_id = "test_camp_001"
    registry.create_campaign(
        campaign_id=campaign_id,
        goal="Fine-tune a model on Hindi",
        project_type="tts",
        budget_cap=150.0,
        gpu_hours_cap=50.0,
    )
    
    campaign = registry.get_campaign(campaign_id)
    assert campaign is not None
    assert campaign.id == campaign_id
    assert campaign.budget_cap == 150.0
    assert campaign.status == "planning"

def test_stage_status_idempotency(registry: ExperimentRegistry) -> None:
    campaign_id = "test_camp_002"
    stage_name = "goal_parsing"
    
    # 1. First run marks as in_progress
    registry.set_stage_status(stage_name, campaign_id, "in_progress")
    stage = registry.get_stage(stage_name, campaign_id)
    assert stage is not None
    assert stage.status == "in_progress"
    
    # 2. Complete the stage
    registry.set_stage_status(
        stage_name,
        campaign_id,
        "completed",
        cached_result_path="/cache/res.json"
    )
    stage_updated = registry.get_stage(stage_name, campaign_id)
    assert stage_updated.status == "completed"
    assert stage_updated.cached_result_path == "/cache/res.json"

def test_register_and_update_run(registry: ExperimentRegistry) -> None:
    campaign_id = "test_camp_003"
    run_id = "run_001"
    
    # Register Campaign first
    registry.create_campaign(campaign_id, "Goal", "tts", 100, 100)
    
    # Register Run
    run = registry.register_run(
        run_id=run_id,
        campaign_id=campaign_id,
        track_id="track_1",
        config={"learning_rate": 1e-4},
    )
    assert run.id == run_id
    assert run.status == "queued"
    
    # Update Run metrics
    registry.update_run(run_id, status="completed", metrics={"wer": 4.5}, gpu_hours=2.5)
    
    runs = registry.get_runs(campaign_id)
    assert len(runs) == 1
    assert runs[0].status == "completed"
    assert runs[0].metrics["wer"] == 4.5
    assert runs[0].gpu_hours == 2.5

def test_promote_champion(registry: ExperimentRegistry) -> None:
    campaign_id = "test_camp_004"
    run_id = "run_002"
    
    registry.create_campaign(campaign_id, "Goal", "tts", 100, 100)
    registry.register_run(run_id, campaign_id, "track_1", {})
    
    # Register checkpoints
    cp1 = registry.register_checkpoint("cp1", run_id, campaign_id, 1000, "/path/1")
    cp2 = registry.register_checkpoint("cp2", run_id, campaign_id, 2000, "/path/2")
    
    assert not cp1.is_champion
    assert not cp2.is_champion
    
    # Promote one
    registry.promote_champion("cp2", campaign_id)
    
    # Verify promotion
    champ = registry.get_champion(campaign_id)
    assert champ is not None
    assert champ.id == "cp2"
    assert champ.is_champion

def test_get_overdue_pods(registry: ExperimentRegistry) -> None:
    campaign_id = "test_camp_005"
    
    now = datetime.datetime.utcnow()
    past = now - datetime.timedelta(hours=1)
    future = now + datetime.timedelta(hours=2)
    
    # Register normal and overdue pods
    registry.register_pod("pod_normal", campaign_id, "track_1", "RTX 4090", 0.44, future)
    registry.register_pod("pod_overdue", campaign_id, "track_1", "RTX 4090", 0.44, past)
    
    overdue = registry.get_overdue_pods()
    assert len(overdue) == 1
    assert overdue[0].id == "pod_overdue"
