#!/usr/bin/env python3
"""CLI interface for AutonomousLab R&D Pipeline."""

from __future__ import annotations

import click
from dotenv import load_dotenv
from loguru import logger
from autonomouslab.orchestrator import Orchestrator

# Configure Loguru to write to console and a file
logger.add("audit.log", rotation="10 MB", level="DEBUG")

@click.group()
def cli() -> None:
    """AutonomousLab — Autonomous R&D Pipeline for GenAI models fine-tuning."""
    load_dotenv()

@cli.command()
@click.option("--goal", required=True, type=str, help="Research goal in plain English (e.g. 'Fine-tune IndexTTS2 on Hindi')")
@click.option("--project-type", default="tts", type=click.Choice(["tts", "llm", "video", "vision"]), help="Project domain type")
@click.option("--budget", default=200.0, type=float, help="Dollar budget cap")
@click.option("--gpu-hours", default=100.0, type=float, help="GPU hours budget cap")
@click.option("--dry-run", is_flag=True, help="Run campaign stages in plan-only dry-run mode (skips real GPU provisioning)")
def run(goal: str, project_type: str, budget: float, gpu_hours: float, dry_run: bool) -> None:
    """Start a new research and fine-tuning campaign."""
    click.echo(f"Initializing Orchestrator for Campaign...")
    try:
        orch = Orchestrator()
        campaign_id = orch.run_campaign(
            goal=goal,
            project_type=project_type,
            budget=budget,
            gpu_hours=gpu_hours,
            dry_run=dry_run,
        )
        click.secho(f"\n[SUCCESS] Campaign completed. ID: {campaign_id}", fg="green", bold=True)
    except Exception as e:
        click.secho(f"\n[CRASH] Campaign crashed: {e}", fg="red", bold=True)
        raise click.Abort()

@cli.command()
@click.argument("campaign_id", required=True, type=str)
def status(campaign_id: str) -> None:
    """Show detailed status of a specific campaign."""
    try:
        orch = Orchestrator()
        info = orch.get_campaign_status(campaign_id)
        if "error" in info:
            click.secho(info["error"], fg="red")
            return
            
        click.secho(f"\n==========================================", fg="cyan")
        click.secho(f"CAMPAIGN STATUS: {campaign_id}", fg="cyan", bold=True)
        click.secho(f"==========================================", fg="cyan")
        click.echo(f"Goal:         {info['goal']}")
        click.echo(f"Domain:       {info['project_type'].upper()}")
        click.echo(f"Status:       {info['status'].upper()}")
        click.echo(f"Total Spend:  ${info['total_spend']:.2f} / ${info['budget_cap']:.2f}")
        click.echo(f"GPU Hours:    {info['gpu_hours_spent']:.1f} / {info['gpu_hours_cap']:.1f}")
        click.echo(f"Active Pods:  {info['active_pods_count']}")
        click.echo(f"Runs Total:   {info['total_runs']}")
        click.echo(f"Champion Checkpoint: {info['champion_checkpoint'] or 'None'}")
        
        click.secho(f"\nPipeline Stages:", fg="cyan", bold=True)
        for stage, sdata in info["stages"].items():
            color = "green" if sdata["status"] == "completed" else "yellow" if sdata["status"] == "in_progress" else "red" if sdata["status"] == "failed" else "white"
            click.secho(f"  - {stage:<25} [{sdata['status'].upper()}]", fg=color)
            if sdata["error"]:
                click.echo(f"    Error: {sdata['error']}")
        click.echo()
    except Exception as e:
        click.secho(f"Error querying campaign status: {e}", fg="red")

@cli.command()
@click.argument("gate_id", required=True, type=str)
@click.argument("action", type=click.Choice(["approve", "modify", "stop"]), required=True)
def gate(gate_id: str, action: str) -> None:
    """Respond to a pending human gate approval (CLI manual fallback)."""
    # In Phase 1, wait_for_approval reads from stdin if interactive.
    # This command can be used to manually force-change gate stage statuses in the DB.
    try:
        orch = Orchestrator()
        # Find if there's any active campaign matching the gate or stage
        # We look up pending stage statuses in the DB
        with orch.registry.session_scope() as session:
            from autonomouslab.state.registry import StageStatus, AuditLog
            # Check for stage in_progress
            stages = session.query(StageStatus).filter(StageStatus.status == "in_progress").all()
            if not stages:
                click.echo("No active pending stages/gates found in registry.")
                return
                
            for stage in stages:
                click.echo(f"Resolving stage/gate {stage.stage_name} for Campaign {stage.campaign_id} to: {action}")
                if action == "approve":
                    stage.status = "completed"
                elif action == "stop":
                    stage.status = "failed"
                    stage.error_message = "Stopped by human intervention via CLI gate command."
                
                # Add audit log
                audit = AuditLog(
                    agent="CLI",
                    action="gate_override",
                    details={"gate_name": gate_id, "action": action, "stage": stage.stage_name},
                    campaign_id=stage.campaign_id,
                )
                session.add(audit)
            click.secho("Gate override successfully applied to active pending stages.", fg="green")
    except Exception as e:
        click.secho(f"Error applying gate override: {e}", fg="red")

if __name__ == "__main__":
    cli()
