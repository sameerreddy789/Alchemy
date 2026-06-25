"""HuggingFace Hub Tool — Search, download, and publish models & datasets.

Agents use this module instead of calling ``huggingface_hub`` directly.
The HF token is loaded from the ``HF_TOKEN`` environment variable.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from loguru import logger
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from huggingface_hub import (
    HfApi,
    ModelCard,
    snapshot_download,
    create_repo,
    upload_file,
    upload_folder,
)
from huggingface_hub.utils import (
    HfHubHTTPError,
    RepositoryNotFoundError,
)

# ── Initialisation ──────────────────────────────────────────────────────
load_dotenv()

_HF_TOKEN: str | None = os.getenv("HF_TOKEN")
_api = HfApi(token=_HF_TOKEN)

if not _HF_TOKEN:
    logger.warning(
        "HF_TOKEN not set — read-only operations will work for public repos, "
        "but push_model will fail.  Set the token in your .env file."
    )

# ── Retry decorator ────────────────────────────────────────────────────

_hf_retry = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type(
        (ConnectionError, TimeoutError, OSError, HfHubHTTPError)
    ),
    reraise=True,
)


# ── Public API ──────────────────────────────────────────────────────────

@_hf_retry
def search_models(
    query: str,
    author: str | None = None,
    limit: int = 20,
    sort: str = "downloads",
    direction: int = -1,
) -> list[dict[str, Any]]:
    """Search HuggingFace Hub for models.

    Parameters
    ----------
    query:
        Free-text search term (e.g. ``"indic tts"``).
    author:
        Filter by model author / organisation.
    limit:
        Maximum number of results.
    sort:
        Sort field (``"downloads"``, ``"likes"``, ``"lastModified"``).
    direction:
        ``-1`` for descending, ``1`` for ascending.

    Returns
    -------
    list[dict]
        Each dict contains ``model_id``, ``author``, ``downloads``,
        ``likes``, ``pipeline_tag``, ``tags``, ``last_modified``.
    """
    logger.info(f"Searching HF models | query={query!r} author={author} limit={limit}")

    kwargs: dict[str, Any] = {
        "search": query,
        "limit": limit,
        "sort": sort,
    }
    if author:
        kwargs["author"] = author

    models = list(_api.list_models(**kwargs))

    results: list[dict[str, Any]] = []
    for m in models:
        results.append({
            "model_id": m.modelId,
            "author": m.author or "",
            "downloads": getattr(m, "downloads", 0) or 0,
            "likes": getattr(m, "likes", 0) or 0,
            "pipeline_tag": getattr(m, "pipeline_tag", None),
            "tags": list(getattr(m, "tags", []) or []),
            "last_modified": str(getattr(m, "lastModified", "")),
        })

    logger.info(f"Found {len(results)} models for query {query!r}")
    return results


@_hf_retry
def search_datasets(
    query: str,
    language: str | None = None,
    limit: int = 20,
    sort: str = "downloads",
    direction: int = -1,
) -> list[dict[str, Any]]:
    """Search HuggingFace Hub for datasets.

    Parameters
    ----------
    query:
        Free-text search term.
    language:
        ISO-639 language code filter (e.g. ``"hi"`` for Hindi).
    limit:
        Maximum number of results.
    sort:
        Sort field.
    direction:
        ``-1`` for descending, ``1`` for ascending.

    Returns
    -------
    list[dict]
        Each dict contains ``dataset_id``, ``author``, ``downloads``,
        ``likes``, ``tags``, ``last_modified``.
    """
    logger.info(
        f"Searching HF datasets | query={query!r} language={language} limit={limit}"
    )

    kwargs: dict[str, Any] = {
        "search": query,
        "limit": limit,
        "sort": sort,
    }
    if language:
        kwargs["language"] = language

    datasets = list(_api.list_datasets(**kwargs))

    results: list[dict[str, Any]] = []
    for d in datasets:
        results.append({
            "dataset_id": d.id,
            "author": d.author or "",
            "downloads": getattr(d, "downloads", 0) or 0,
            "likes": getattr(d, "likes", 0) or 0,
            "tags": list(getattr(d, "tags", []) or []),
            "last_modified": str(getattr(d, "lastModified", "")),
        })

    logger.info(f"Found {len(results)} datasets for query {query!r}")
    return results


@_hf_retry
def push_model(
    local_path: str,
    repo_id: str,
    model_card: str,
    commit_message: str = "Upload model",
    private: bool = False,
) -> str:
    """Push model files and a model card to HuggingFace Hub.

    Parameters
    ----------
    local_path:
        Path to the local directory containing model weights + config.
    repo_id:
        Target repository (e.g. ``"myorg/my-model"``).
    model_card:
        Markdown content for the model card (``README.md``).
    commit_message:
        Git commit message for the upload.
    private:
        Whether the repository should be private.

    Returns
    -------
    str
        URL of the published model on HuggingFace Hub.
    """
    if not _HF_TOKEN:
        raise RuntimeError(
            "HF_TOKEN is required for push_model.  "
            "Set it in your .env file."
        )

    local = Path(local_path)
    if not local.is_dir():
        raise FileNotFoundError(f"Local model path does not exist: {local_path}")

    logger.info(
        f"Pushing model to HF | repo={repo_id} | "
        f"local={local_path} | private={private}"
    )

    # Create or get the repo.
    _api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        exist_ok=True,
        private=private,
    )

    # Write the model card.
    model_card_path = local / "README.md"
    model_card_path.write_text(model_card, encoding="utf-8")
    logger.debug(f"Model card written to {model_card_path}")

    # Upload the entire folder.
    _api.upload_folder(
        folder_path=str(local),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
    )

    url = f"https://huggingface.co/{repo_id}"
    logger.info(f"Model pushed successfully → {url}")
    return url


@_hf_retry
def download_model(
    repo_id: str,
    local_dir: str,
    revision: str | None = None,
    allow_patterns: list[str] | None = None,
    ignore_patterns: list[str] | None = None,
) -> str:
    """Download a model from HuggingFace Hub.

    Parameters
    ----------
    repo_id:
        Repository identifier (e.g. ``"meta-llama/Llama-3-8B"``).
    local_dir:
        Local directory to save files into.
    revision:
        Git revision (branch, tag, or commit hash).  ``None`` = main.
    allow_patterns:
        Only download files matching these glob patterns.
    ignore_patterns:
        Skip files matching these glob patterns.

    Returns
    -------
    str
        Absolute path to the downloaded snapshot directory.
    """
    logger.info(
        f"Downloading model from HF | repo={repo_id} | "
        f"local_dir={local_dir} | revision={revision}"
    )

    try:
        path = snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            revision=revision,
            token=_HF_TOKEN,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
        )
    except RepositoryNotFoundError:
        raise FileNotFoundError(
            f"HuggingFace repository '{repo_id}' not found.  "
            f"Check the repo ID and ensure you have access."
        )

    logger.info(f"Model downloaded to {path}")
    return str(path)
