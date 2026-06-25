"""Notification and Human Gate approval system."""

from __future__ import annotations

import os
import sys
import time
import httpx
from typing import Any
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

def _safe_print(text: str, end: str = "\n") -> None:
    try:
        print(text, end=end, flush=True)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "ascii"
        clean_text = text.encode(encoding, errors="replace").decode(encoding)
        print(clean_text, end=end, flush=True)

def send_notification(
    message: str,
    channel: str | None = None,
    title: str | None = None,
    level: str | None = None,
) -> None:
    """Send a notification message.
    
    If channel is not specified, it checks SLACK_WEBHOOK_URL.
    """
    if channel is None:
        channel = "slack" if os.getenv("SLACK_WEBHOOK_URL") else "cli"

    prefix = ""
    if title:
        prefix += f"[{title}] "
    if level:
        prefix += f"({level.upper()}) "
    full_message = f"{prefix}{message}"

    logger.info(f"[Notification] [{channel.upper()}]: {full_message}")

    if channel == "slack":
        webhook_url = os.getenv("SLACK_WEBHOOK_URL")
        if webhook_url:
            try:
                # Synchronous POST request using httpx
                response = httpx.post(webhook_url, json={"text": full_message}, timeout=10.0)
                if response.status_code != 200:
                    logger.warning(f"Slack webhook returned code {response.status_code}: {response.text}")
            except Exception as e:
                logger.error(f"Failed to send Slack webhook notification: {e}")
        else:
            logger.warning("SLACK_WEBHOOK_URL not set in environment. Falling back to CLI.")
            _safe_print(f"\n[ALERT]: {full_message}\n")
    elif channel == "telegram":
        logger.debug("Telegram notifications are stubbed in Phase 1.")
    else:
        # Default/CLI
        _safe_print(f"\n[ALERT]: {full_message}\n")

def send_gate_notification(gate_name: str, context: dict[str, Any], approval_options: list[str] | None = None) -> None:
    """Send formatted notification for a human gate requiring approval."""
    if approval_options is None:
        approval_options = ["approve", "modify", "stop"]

    msg = (
        f"[GATE TRIGGERED]: {gate_name}\n"
        f"Details:\n"
    )
    for k, v in context.items():
        msg += f"- {k}: {v}\n"
    msg += f"Options: {', '.join(approval_options)}"

    send_notification(msg)

def wait_for_approval(gate_name: str, timeout_minutes: int = 60, default_action: str = "stop") -> str:
    """Wait for human decision. Returns 'approve', 'modify', or 'stop'.
    
    For Phase 1 CLI approval: prompts user in terminal.
    If timeout_minutes is 0, wait indefinitely (e.g. PRE_PUBLISH).
    """
    logger.info(f"Waiting for human approval at gate: {gate_name} (Timeout: {timeout_minutes}m, Default: {default_action})")

    # In Phase 1 CLI mode, we block and prompt the terminal:
    # (Since we are running in an interactive terminal, we can use simple input)
    prompt = f"\n=== GATE: {gate_name} APPROVAL REQUIRED ===\n"
    prompt += f"Timeout: {timeout_minutes} minutes (Default: {default_action})\n"
    prompt += "Please enter one of [approve / modify / stop]: "
    
    _safe_print(prompt, end="")
    
    # We can implement a simple input check or mock it if stdout is not interactive.
    # To prevent getting stuck in automated non-interactive runner scripts, let's check if stdin is a tty.
    if sys.stdin.isatty():
        try:
            # Let's prompt
            user_input = input().strip().lower()
            if user_input in ["approve", "y", "yes", "a"]:
                return "approve"
            elif user_input in ["modify", "m"]:
                return "modify"
            elif user_input in ["stop", "s", "n", "no"]:
                return "stop"
            else:
                logger.warning(f"Invalid input '{user_input}'. Using default action: {default_action}")
                return default_action
        except KeyboardInterrupt:
            logger.warning("\nApproval interrupted. Using default action: stop")
            return "stop"
        except Exception as e:
            logger.warning(f"Error reading input: {e}. Using default action: {default_action}")
            return default_action
    else:
        # Non-interactive shell (like tests or background task runner).
        # We auto-apply the default action unless it's configured otherwise.
        logger.info(f"Non-interactive terminal detected. Auto-applying default action: {default_action}")
        return default_action
