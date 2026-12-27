"""2-pass ingestion pipeline orchestrating ScraperAdapter, scoring, and persistence."""

from src.pipeline.ingestion import run_niche_scan

__all__ = ["run_niche_scan"]
