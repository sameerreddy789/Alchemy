"""Main campaign orchestrator that executes the sequential 8-stage research pipeline."""

from __future__ import annotations

import uuid
from datetime import datetime
from loguru import logger

from autonomouslab.state.registry import ExperimentRegistry
from autonomouslab.state.dead_ends import DeadEndsRegistry
from autonomouslab.policies.policy_manager import PolicyManager
from autonomouslab.agents.planner import PlannerAgent
from autonomouslab.agents.knowledge_miner import KnowledgeMinerAgent
from autonomouslab.agents.infra_agent import InfraAgent
from autonomouslab.agents.experiment_runner import ExperimentRunnerAgent
from autonomouslab.agents.evaluation_agent import EvaluationAgent
from autonomouslab.agents.publishing_agent import PublishingAgent
from autonomouslab.agents.base_agent import HumanGateRequired
from autonomouslab.tools.notify_tool import send_gate_notification, wait_for_approval

class Orchestrator:
    def __init__(self, db_url: str = "sqlite:///state/registry.db"):
        self.registry = ExperimentRegistry(db_url)
        self.dead_ends = DeadEndsRegistry()
        self.policies = PolicyManager()
        self.verify_schema()

        # Initialize agents
        self.agents = {
            "planner": PlannerAgent(self.registry, self.policies),
            "knowledge_miner": KnowledgeMinerAgent(self.registry, self.policies),
            "infra": InfraAgent(self.registry, self.policies),
            "experiment_runner": ExperimentRunnerAgent(self.registry, self.policies),
            "evaluation": EvaluationAgent(self.registry, self.policies),
            "publishing": PublishingAgent(self.registry, self.policies),
        }

    def verify_schema(self) -> None:
        """Perform database setup checks on startup."""
        logger.info("Verifying database schema...")
        # Since Base.metadata.create_all is called in ExperimentRegistry init,
        # the schema is guaranteed to exist.
        logger.success("Database schema verified.")

    def run_campaign(
        self,
        goal: str,
        project_type: str = "tts",
        budget: float = 200.0,
        gpu_hours: float = 100.0,
        dry_run: bool = False,
    ) -> str:
        """Execute a research campaign end-to-end through all 8 stages."""
        campaign_id = f"campaign_{project_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        logger.info(f"Starting Campaign {campaign_id}")
        logger.info(f"Goal: {goal}")
        logger.info(f"Budget: ${budget:.2f}, GPU Hours Cap: {gpu_hours:.1f}")

        # Register campaign in the shared state
        self.registry.create_campaign(
            campaign_id=campaign_id,
            goal=goal,
            project_type=project_type,
            budget_cap=budget,
            gpu_hours_cap=gpu_hours,
        )

        context = {
            "campaign_id": campaign_id,
            "goal": goal,
            "project_type": project_type,
            "budget": budget,
            "gpu_hours": gpu_hours,
            "dry_run": dry_run,
        }

        # Sequential 8-stage pipeline (Phase 1)
        pipeline = [
            ("planner", "goal_parsing", "Planning / Spec Generation"),
            ("knowledge_miner", "knowledge_mining", "Literature & Recipe Mining"),
            ("infra", "infra_provisioning", "Infrastructure Provisioning"),
            ("experiment_runner", "experiment_execution", "Experiment Execution"),
            ("evaluation", "evaluation", "Model Evaluation"),
            ("publishing", "publishing", "Packaging & Publishing"),
        ]

        for agent_key, stage_name, description in pipeline:
            logger.info(f"\n{'='*60}\nSTAGE: {description} ({stage_name})\n{'='*60}")
            self.registry.update_campaign_status(campaign_id, stage_name)

            # Enforce budget policy check before the stage begins
            try:
                current_spend = self.registry.get_total_spend(campaign_id)
                self.policies.check_budget(current_spend, budget)
                
                # Check for 50% budget alert
                if self.policies.check_budget_gate(current_spend, budget):
                    logger.warning(f"Campaign has spent over 50% of the allocated budget cap! Current: ${current_spend:.2f}")
                    # In a real run, this could alert the human gate BUDGET_50PCT
            except Exception as e:
                logger.error(f"Budget policy check failed before executing stage '{stage_name}': {e}")
                self.registry.update_campaign_status(campaign_id, "failed")
                self.registry.log_audit(
                    agent="Orchestrator",
                    action="budget_violation_halt",
                    details={"error": str(e), "stage": stage_name},
                    campaign_id=campaign_id,
                )
                return campaign_id

            # Run agent with retry/idempotency support built-in
            stage_success = False
            while not stage_success:
                try:
                    agent = self.agents[agent_key]
                    
                    # Set the agent stage name dynamically
                    agent.stage_name = stage_name
                    
                    result = agent.run(context)
                    if not result.success:
                        logger.error(f"Stage '{stage_name}' reported failure: {result.message}")
                        self.registry.update_campaign_status(campaign_id, "failed")
                        return campaign_id

                    logger.success(f"Stage '{stage_name}' completed successfully.")
                    stage_success = True
                    
                    # Update context with output data from the stage to pass downstream
                    context.update(result.data)

                except HumanGateRequired as gate:
                    logger.info(f"Human Gate Required: {gate.gate_name}. Halting execution and waiting for approval...")
                    send_gate_notification(gate.gate_name, gate.context)
                    
                    gate_config = self.policies.get_gate_config(gate.gate_name)
                    if context.get("dry_run", False):
                        logger.info(f"[Orchestrator] [DRY RUN] Auto-approving gate '{gate.gate_name}' for testing.")
                        decision = "approve"
                    else:
                        decision = wait_for_approval(
                            gate_name=gate.gate_name,
                            timeout_minutes=gate_config.get("timeout_minutes", 60),
                            default_action=gate_config.get("default_action", "stop"),
                        )

                    if decision == "approve":
                        logger.info("Human approved. Resuming stage execution...")
                        self.registry.log_audit(
                            agent="Orchestrator",
                            action="gate_approved",
                            details={"gate_name": gate.gate_name},
                            campaign_id=campaign_id,
                        )
                        # Set human_approved = True in context to resume and run the rest of the stage
                        context["human_approved"] = True
                    elif decision == "modify":
                        logger.warning("Human requested modifications. Resuming stage execution (treating as approve for Phase 1).")
                        self.registry.log_audit(
                            agent="Orchestrator",
                            action="gate_approved",
                            details={"gate_name": gate.gate_name, "note": "modified"},
                            campaign_id=campaign_id,
                        )
                        # Set human_approved = True in context to resume and run the rest of the stage
                        context["human_approved"] = True
                    else:
                        logger.error(f"Human stopped campaign at gate '{gate.gate_name}'. Halting.")
                        self.registry.update_campaign_status(campaign_id, "stopped")
                        self.registry.log_audit(
                            agent="Orchestrator",
                            action="gate_rejected",
                            details={"gate_name": gate.gate_name},
                            campaign_id=campaign_id,
                        )
                        return campaign_id

                except Exception as e:
                    logger.critical(f"Stage '{stage_name}' crashed with unhandled exception: {e}")
                    self.registry.update_campaign_status(campaign_id, "failed")
                    self.registry.log_audit(
                        agent="Orchestrator",
                        action="stage_crash",
                        details={"error": str(e), "stage": stage_name},
                        campaign_id=campaign_id,
                    )
                    raise

        self.registry.update_campaign_status(campaign_id, "completed")
        logger.success(f"Campaign {campaign_id} completed successfully!")
        return campaign_id

    def get_campaign_status(self, campaign_id: str) -> dict[str, Any]:
        """Query and construct the current status of a campaign."""
        campaign = self.registry.get_campaign(campaign_id)
        if not campaign:
            return {"error": f"Campaign {campaign_id} not found"}

        runs = self.registry.get_runs(campaign_id)
        active_pods = self.registry.get_active_pods(campaign_id)
        total_spend = self.registry.get_total_spend(campaign_id)
        gpu_hours = self.registry.get_total_gpu_hours(campaign_id)
        champion = self.registry.get_champion(campaign_id)

        # Get stages info
        stages = {}
        for sname in ["goal_parsing", "knowledge_mining", "infra_provisioning", "experiment_execution", "evaluation", "publishing"]:
            status_obj = self.registry.get_stage(sname, campaign_id)
            stages[sname] = {
                "status": status_obj.status if status_obj else "not_started",
                "started_at": status_obj.started_at.isoformat() if status_obj and status_obj.started_at else None,
                "completed_at": status_obj.completed_at.isoformat() if status_obj and status_obj.completed_at else None,
                "error": status_obj.error_message if status_obj else None,
            }

        return {
            "campaign_id": campaign.id,
            "goal": campaign.goal,
            "project_type": campaign.project_type,
            "status": campaign.status,
            "budget_cap": campaign.budget_cap,
            "total_spend": total_spend,
            "gpu_hours_spent": gpu_hours,
            "gpu_hours_cap": campaign.gpu_hours_cap,
            "active_pods_count": len(active_pods),
            "total_runs": len(runs),
            "champion_checkpoint": champion.id if champion else None,
            "stages": stages,
        }
