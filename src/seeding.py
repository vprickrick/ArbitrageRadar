"""Strict YAML loader and idempotent seeder for `niches` and `watch_targets`."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import Field

from src.db.repository import Repository
from src.models.domain import NicheConfig, NicheSeed, StrictDomainModel, WatchTarget

DEFAULT_NICHES_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "niches.yaml"


class NichesSeedFile(StrictDomainModel):
    """Top-level schema for `config/niches.yaml`."""

    niches: tuple[NicheSeed, ...] = Field(min_length=1)


class SeedSummary(StrictDomainModel):
    """Summary returned after idempotently seeding niches and watch targets."""

    niches_upserted: int = Field(ge=0)
    watch_targets_upserted: int = Field(ge=0)
    niche_slugs: tuple[str, ...] = ()
    niches_deactivated: int = Field(default=0, ge=0)
    watch_targets_deactivated: int = Field(default=0, ge=0)


def load_niches_config(config_path: Path = DEFAULT_NICHES_CONFIG_PATH) -> NichesSeedFile:
    """Parse and strictly validate a niches YAML file."""
    raw_text = config_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_text)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}, got {type(parsed).__name__}")
    return NichesSeedFile.model_validate(parsed)


def seed_niches_from_yaml(
    repo: Repository,
    config_path: Path = DEFAULT_NICHES_CONFIG_PATH,
    *,
    deactivate_missing: bool = False,
) -> SeedSummary:
    """Idempotently upsert all niches and watch targets from YAML into `repo`.

    When `deactivate_missing=True`, sets `active = FALSE` on any persisted niches or
    watch targets not present in the YAML config without ever deleting historical rows.
    """
    seed_file = load_niches_config(config_path)
    upserted_niches: list[NicheConfig] = []
    upserted_targets: list[WatchTarget] = []

    for niche_seed in seed_file.niches:
        niche = repo.upsert_niche(niche_seed)
        upserted_niches.append(niche)
        for target_seed in niche_seed.watch_targets:
            wt = repo.upsert_watch_target(niche.id, target_seed)
            upserted_targets.append(wt)

    niches_deactivated = 0
    watch_targets_deactivated = 0
    if deactivate_missing:
        niches_deactivated = repo.deactivate_niches_not_in([n.slug for n in upserted_niches])
        watch_targets_deactivated = repo.deactivate_watch_targets_not_in(
            [wt.id for wt in upserted_targets]
        )

    return SeedSummary(
        niches_upserted=len(upserted_niches),
        watch_targets_upserted=len(upserted_targets),
        niche_slugs=tuple(n.slug for n in upserted_niches),
        niches_deactivated=niches_deactivated,
        watch_targets_deactivated=watch_targets_deactivated,
    )
