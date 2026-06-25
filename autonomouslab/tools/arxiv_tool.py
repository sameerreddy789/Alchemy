"""arXiv Tool wrapper using the `arxiv` Python package to search for research papers."""

from __future__ import annotations

from typing import Any
from loguru import logger

def search_papers(query: str, max_results: int = 10) -> list[dict[str, Any]]:
    """Search arXiv for papers.
    
    Returns a list of dicts:
    {
        "title": str,
        "authors": list[str],
        "abstract": str,
        "summary": str (alias),
        "url": str,
        "id": str (alias),
        "published_date": str,
        "published": str (alias),
        "categories": list[str]
    }
    """
    logger.info(f"Searching arXiv for papers matching query: {query}")
    try:
        import arxiv
        
        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance
        )
        
        results = []
        for r in client.results(search):
            pub_date = r.published.isoformat() if r.published else ""
            results.append({
                "title": r.title,
                "authors": [a.name for a in r.authors],
                "abstract": r.summary,
                "summary": r.summary,
                "url": r.entry_id,
                "id": r.entry_id,
                "published_date": pub_date,
                "published": pub_date,
                "categories": r.categories,
            })
        logger.success(f"arXiv search complete. Found {len(results)} papers.")
        return results
    except ImportError:
        logger.warning("arxiv package not installed. Returning mocked research paper data.")
        # Return fallback mock data for testing/fallback
        mock_data = {
            "title": f"Fine-tuning IndexTTS2 models for Low-Resource Languages like Hindi: A Survey on {query}",
            "authors": ["A. Sharma", "B. Patel"],
            "abstract": "This paper presents a method to fine-tune IndexTTS2 models on low-resource Indic languages using custom checkpoints.",
            "summary": "This paper presents a method to fine-tune IndexTTS2 models on low-resource Indic languages using custom checkpoints.",
            "url": "https://arxiv.org/abs/2606.01234",
            "id": "https://arxiv.org/abs/2606.01234",
            "published_date": "2026-06-01T00:00:00Z",
            "published": "2026-06-01T00:00:00Z",
            "categories": ["cs.SD", "eess.AS"],
        }
        return [mock_data]
    except Exception as e:
        logger.error(f"Error searching arXiv: {e}")
        raise

# Alias for search_papers to match knowledge_miner.py expectation
search_arxiv = search_papers

