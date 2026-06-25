"""Unit tests for the PolicyManager enforcing YAML policy files."""

from __future__ import annotations

import pytest
from autonomouslab.policies.policy_manager import (
    PolicyManager,
    BudgetCapReached,
    ForbiddenDataset,
)

def test_budget_cap_enforcement(policy_manager: PolicyManager) -> None:
    # Set cap lower than current spend to trigger exception
    # default max_dollar_spend in YAML policy is 400
    with pytest.raises(BudgetCapReached):
        policy_manager.check_budget(current_spend=450.0, campaign_budget=500.0)

    with pytest.raises(BudgetCapReached):
        policy_manager.check_budget(current_spend=120.0, campaign_budget=100.0)

    # Should not raise exception
    policy_manager.check_budget(current_spend=50.0, campaign_budget=200.0)

def test_budget_gate_trigger(policy_manager: PolicyManager) -> None:
    # Budget policy: alert_at_percent = 50
    # For a campaign budget of 200: 50% is 100
    assert policy_manager.check_budget_gate(current_spend=110.0, campaign_budget=200.0) is True
    assert policy_manager.check_budget_gate(current_spend=50.0, campaign_budget=200.0) is False

def test_dataset_license_check(policy_manager: PolicyManager) -> None:
    # Approved list includes openslr/indic_tts_* and ai4bharat/kathbath
    policy_manager.check_data_license("ai4bharat/kathbath")
    policy_manager.check_data_license("openslr/indic_tts_hindi")
    
    with pytest.raises(ForbiddenDataset):
        policy_manager.check_data_license("unapproved_dataset/raw_audio")

def test_publish_thresholds_check(policy_manager: PolicyManager) -> None:
    # publish_policy thresholds: WER improvement > 5.0, MOS > 3.5, similarity > 0.8
    passing_metrics = {
        "wer_improvement": 6.2,
        "mos_score": 3.8,
        "speaker_similarity": 0.85
    }
    failing_metrics = {
        "wer_improvement": 3.1, # below 5.0
        "mos_score": 3.8,
        "speaker_similarity": 0.85
    }
    
    assert policy_manager.check_publish_thresholds(passing_metrics) is True
    assert policy_manager.check_publish_thresholds(failing_metrics) is False
