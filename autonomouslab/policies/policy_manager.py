"""Policy Manager for loading and enforcing YAML-based policy constraints."""

from __future__ import annotations

import os
import yaml
import fnmatch
from typing import Any

# Custom exceptions
class BudgetCapReached(Exception):
    """Raised when spent budget or GPU hours exceed the configured caps."""
    pass

class ForbiddenDataset(Exception):
    """Raised when a dataset violates licensing or approval policies."""
    pass

class PolicyViolation(Exception):
    """General exception for policy rule breaches."""
    pass


class PolicyManager:
    def __init__(self, policies_dir: str | None = None):
        if policies_dir is None:
            # Default to the sibling "policies" folder next to this file
            policies_dir = os.path.dirname(os.path.abspath(__file__))
        self.policies_dir = policies_dir
        self.policies: dict[str, Any] = {}
        self.load_policies()

    def load_policies(self) -> None:
        """Load all YAML policy files in the policies directory."""
        if not os.path.exists(self.policies_dir):
            raise FileNotFoundError(f"Policies directory not found: {self.policies_dir}")

        for filename in os.listdir(self.policies_dir):
            if filename.endswith(".yaml") or filename.endswith(".yml"):
                policy_name = os.path.splitext(filename)[0]
                filepath = os.path.join(self.policies_dir, filename)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        self.policies[policy_name] = yaml.safe_load(f) or {}
                except Exception as e:
                    raise PolicyViolation(f"Failed to parse policy file {filename}: {e}")

    def get_budget_policy(self) -> dict[str, Any]:
        return self.policies.get("budget_policy", {})

    def get_publish_policy(self) -> dict[str, Any]:
        return self.policies.get("publish_policy", {})

    def get_data_policy(self) -> dict[str, Any]:
        return self.policies.get("data_policy", {})

    def get_llm_config(self) -> dict[str, Any]:
        return self.policies.get("llm_policy", {})

    def get_gate_config(self, gate_name: str) -> dict[str, Any]:
        gate_policy = self.policies.get("gate_policy", {})
        gates = gate_policy.get("gates", {})
        if gate_name not in gates:
            # Return sensible defaults
            return {
                "timeout_minutes": gate_policy.get("timeout_minutes", 60),
                "default_action": "stop",
                "info_shown": [],
            }
        return gates[gate_name]

    def check_budget(self, current_spend: float, campaign_budget: float) -> None:
        """Enforce budget limits. Raises BudgetCapReached if exceeded."""
        budget_policy = self.get_budget_policy()
        max_spend_policy = budget_policy.get("max_dollar_spend", float("inf"))
        
        # Determine actual cap (tightest limit)
        effective_cap = min(campaign_budget, max_spend_policy)
        
        if current_spend >= effective_cap:
            raise BudgetCapReached(
                f"Current spend ${current_spend:.2f} meets or exceeds "
                f"the budget cap of ${effective_cap:.2f}."
            )

    def check_budget_gate(self, current_spend: float, campaign_budget: float) -> bool:
        """Check if budget consumption warrants a warning/gate check (e.g. 50% spent)."""
        budget_policy = self.get_budget_policy()
        alert_percent = budget_policy.get("alert_at_percent", 50)
        
        effective_cap = min(campaign_budget, budget_policy.get("max_dollar_spend", float("inf")))
        
        if effective_cap > 0 and (current_spend / effective_cap) * 100.0 >= alert_percent:
            return True
        return False

    def check_data_license(self, dataset_id: str) -> None:
        """Validate if dataset is approved and licensing is compliant.
        
        Raises ForbiddenDataset on violation.
        """
        data_policy = self.get_data_policy()
        approved = data_policy.get("approved_datasets", [])
        
        # Check against approved patterns (using wildcard fnmatch)
        is_approved = False
        for pattern in approved:
            if fnmatch.fnmatch(dataset_id, pattern):
                is_approved = True
                break

        if not is_approved:
            raise ForbiddenDataset(
                f"Dataset '{dataset_id}' is not in the approved datasets list."
            )

    def check_publish_thresholds(self, metrics: dict[str, Any]) -> bool:
        """Check if evaluation metrics satisfy the publication thresholds.
        
        metrics parameter should contain key/value pairs, e.g.
        {
          "wer_improvement": 6.2,
          "mos_score": 3.8,
          "speaker_similarity": 0.82
        }
        """
        publish_policy = self.get_publish_policy()
        
        min_wer_imp = publish_policy.get("min_wer_improvement_over_baseline", 5.0)
        min_mos = publish_policy.get("min_mos_score", 3.5)
        min_spk_sim = publish_policy.get("min_speaker_similarity", 0.80)
        
        # Check WER improvement
        wer_imp = metrics.get("wer_improvement", metrics.get("wer", 0.0))
        # Note: If checking raw WER, lower is better. If checking improvement, higher is better.
        # Let's check wer_improvement if explicitly provided, else default to passing.
        if "wer_improvement" in metrics and metrics["wer_improvement"] < min_wer_imp:
            return False
            
        if "mos_score" in metrics and metrics["mos_score"] < min_mos:
            return False
            
        if "speaker_similarity" in metrics and metrics["speaker_similarity"] < min_spk_sim:
            return False
            
        return True
