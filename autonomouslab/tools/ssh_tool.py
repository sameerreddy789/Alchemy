"""SSH Tool wrapper around Paramiko for SSH and SFTP operations on RunPod instances."""

from __future__ import annotations

import os
from typing import Tuple
from loguru import logger
import paramiko
from dotenv import load_dotenv

load_dotenv()

def _get_ssh_client(host: str, port: int = 22, timeout: int = 15) -> paramiko.SSHClient:
    """Helper to create and connect a Paramiko SSH client using configured keys."""
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    key_path = os.getenv("RUNPOD_SSH_KEY_PATH")
    
    # Extract host/IP and username
    username = "root"
    if "@" in host:
        username, host = host.split("@", 1)

    try:
        if key_path and os.path.exists(key_path):
            logger.debug(f"Connecting to {host}:{port} using private key: {key_path}")
            # Try loading different private key types
            for key_class in [paramiko.RSAKey, paramiko.Ed25519Key, paramiko.ECDSAKey]:
                try:
                    private_key = key_class.from_private_key_file(key_path)
                    client.connect(
                        hostname=host,
                        port=port,
                        username=username,
                        pkey=private_key,
                        timeout=timeout,
                    )
                    return client
                except paramiko.PasswordRequiredException:
                    logger.error(f"Private key {key_path} is encrypted and requires a password.")
                    raise
                except Exception:
                    continue
            raise RuntimeError(f"Could not load private key from {key_path} with any supported key type.")
        else:
            # Try default key loading
            logger.debug(f"Connecting to {host}:{port} using system/default SSH agent/keys")
            client.connect(
                hostname=host,
                port=port,
                username=username,
                timeout=timeout,
                allow_agent=True,
                look_for_keys=True,
            )
            return client
    except Exception as e:
        logger.error(f"Failed to connect to SSH host {host}:{port}: {e}")
        raise

def run_command(host: str, command: str, port: int = 22, timeout: int = 300) -> Tuple[str, str, int]:
    """Execute a command via SSH. Returns (stdout, stderr, exit_code)."""
    logger.info(f"Executing remote command on {host}: {command}")
    client = None
    try:
        client = _get_ssh_client(host, port=port)
        stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
        
        # Read channels
        exit_code = stdout.channel.recv_exit_status()
        out_str = stdout.read().decode("utf-8", errors="replace")
        err_str = stderr.read().decode("utf-8", errors="replace")
        
        logger.debug(f"Remote command finished with exit code {exit_code}")
        return out_str, err_str, exit_code
    except Exception as e:
        logger.error(f"SSH command execution failed on {host}: {e}")
        raise
    finally:
        if client:
            client.close()

def upload_file(host: str, local_path: str, remote_path: str, port: int = 22) -> None:
    """Upload a local file to the remote host via SFTP."""
    logger.info(f"Uploading local file {local_path} to {host}:{remote_path}")
    client = None
    try:
        client = _get_ssh_client(host, port=port)
        sftp = client.open_sftp()
        sftp.put(local_path, remote_path)
        sftp.close()
        logger.success(f"Successfully uploaded {local_path} to remote {remote_path}")
    except Exception as e:
        logger.error(f"SFTP upload failed: {e}")
        raise
    finally:
        if client:
            client.close()

def download_file(host: str, remote_path: str, local_path: str, port: int = 22) -> None:
    """Download a remote file to local filesystem via SFTP."""
    logger.info(f"Downloading remote file {remote_path} from {host} to {local_path}")
    client = None
    try:
        client = _get_ssh_client(host, port=port)
        sftp = client.open_sftp()
        # Ensure local dir exists
        local_dir = os.path.dirname(local_path)
        if local_dir and not os.path.exists(local_dir):
            os.makedirs(local_dir, exist_ok=True)
        sftp.get(remote_path, local_path)
        sftp.close()
        logger.success(f"Successfully downloaded {remote_path} to local {local_path}")
    except Exception as e:
        logger.error(f"SFTP download failed: {e}")
        raise
    finally:
        if client:
            client.close()

def tail_log(host: str, log_path: str, n_lines: int = 50, port: int = 22) -> str:
    """Get the last N lines of a log file on the remote host."""
    command = f"tail -n {n_lines} {log_path}"
    stdout, stderr, exit_code = run_command(host, command, port=port)
    if exit_code != 0:
        logger.warning(f"Tail log returned non-zero code {exit_code}: {stderr}")
        return f"[Error tailing log {log_path}]: {stderr}"
    return stdout

# ── Agent compatibility wrappers ────────────────────────────────────────

def ssh_execute(host: str, command: str, port: int = 22, timeout: int = 300) -> str:
    """Run command via SSH, returning stdout as string."""
    stdout, stderr, exit_code = run_command(host, command, port=port, timeout=timeout)
    return stdout

def ssh_upload_file(
    host: str,
    remote_path: str,
    local_path: str | None = None,
    local_content: str | None = None,
    port: int = 22,
) -> None:
    """Upload file to remote host. Can accept local file path or raw content string."""
    if local_content is not None:
        import tempfile
        # Write content to temp file first, then upload it
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".tmp", encoding="utf-8") as f:
            f.write(local_content)
            temp_name = f.name
        try:
            upload_file(host, temp_name, remote_path, port=port)
        finally:
            try:
                os.remove(temp_name)
            except OSError:
                pass
    elif local_path is not None:
        upload_file(host, local_path, remote_path, port=port)
    else:
        raise ValueError("Must provide either local_path or local_content to ssh_upload_file.")

def ssh_download_file(
    host: str,
    remote_path: str,
    local_path: str | None = None,
    port: int = 22,
) -> str | None:
    """Download remote file. If local_path is not provided, returns content as string."""
    if local_path is not None:
        download_file(host, remote_path, local_path, port=port)
        return None
    else:
        import tempfile
        with tempfile.NamedTemporaryFile("w+", delete=False, suffix=".tmp", encoding="utf-8") as f:
            temp_name = f.name
        try:
            download_file(host, remote_path, temp_name, port=port)
            with open(temp_name, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            return content
        finally:
            try:
                os.remove(temp_name)
            except OSError:
                pass

