#!/usr/bin/env python3
"""Pod Watchdog — Dead Man's Switch

Runs as a separate script or cron job to terminate pods that exceed their TTL.
This is the financial safety net that protects against orchestrator failure.

Cron setup example:
*/30 * * * * cd /path/to/autonomouslab && python -m autonomouslab.tools.pod_watchdog
"""

from __future__ import annotations

import os
import sys

# Ensure autonomouslab is in python path
parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from loguru import logger
from autonomouslab.state.registry import ExperimentRegistry
from autonomouslab.tools.runpod_tool import terminate_pod
from autonomouslab.tools.notify_tool import send_notification

def terminate_orphaned_pods(db_url: str = "sqlite:///state/registry.db") -> None:
    """Find and terminate pods past their expected_termination time."""
    logger.info("Watchdog checking for overdue running GPU pods...")
    
    # 1. Query registry
    registry = ExperimentRegistry(db_url)
    overdue_pods = registry.get_overdue_pods()
    
    if not overdue_pods:
        logger.info("No overdue pods found.")
        return
        
    logger.warning(f"Found {len(overdue_pods)} overdue pods that have exceeded their TTL!")
    
    # 2. Terminate each pod
    for pod in overdue_pods:
        logger.warning(f"Terminating orphaned/overdue pod: ID={pod.id}, Campaign={pod.campaign_id}, Track={pod.track_id}")
        try:
            success = terminate_pod(pod.id)
            if success:
                logger.success(f"Pod {pod.id} terminated successfully via RunPod API.")
                # 3. Update status in registry
                registry.update_pod_status(pod.id, "terminated_by_watchdog")
                
                # 4. Send notification
                msg = (
                    f"⚠️ [WATCHDOG ALERT] Overdue RunPod instance terminated automatically!\n"
                    f"• *Instance ID*: {pod.id}\n"
                    f"• *Campaign*: {pod.campaign_id}\n"
                    f"• *Track ID*: {pod.track_id}\n"
                    f"• *GPU Type*: {pod.gpu_type}\n"
                    f"• *Reason*: Exceeded TTL expected termination threshold."
                )
                send_notification(msg)
                
                # 5. Log audit trail
                registry.log_audit(
                    agent="PodWatchdog",
                    action="auto_terminate_pod",
                    details={
                        "pod_id": pod.id,
                        "campaign_id": pod.campaign_id,
                        "track_id": pod.track_id,
                        "gpu_type": pod.gpu_type,
                    },
                    campaign_id=pod.campaign_id,
                )
            else:
                logger.error(f"Failed to terminate pod {pod.id} via RunPod API. Will retry next watchdog run.")
                send_notification(f"🚨 [WATCHDOG ERROR] Failed to terminate overdue pod {pod.id}! Immediate manual check required!")
        except Exception as e:
            logger.error(f"Critical error terminating pod {pod.id}: {e}")
            send_notification(f"🚨 [WATCHDOG EXCEPTION] Error while terminating pod {pod.id}: {e}")

if __name__ == "__main__":
    # Custom db_url can be passed if needed
    db_env_url = os.getenv("AUTONOMOUSLAB_DB_URL", "sqlite:///state/registry.db")
    terminate_orphaned_pods(db_url=db_env_url)
