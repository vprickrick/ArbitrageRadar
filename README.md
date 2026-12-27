# ArbitrageRadar

**Autonomous Short-Form Content Intelligence & Format-Arbitrage Pipeline.**  
ArbitrageRadar discovers repeatable breakout formats across TikTok and Instagram using deterministic 2-pass scoring before spending a single multimodal LLM token, then tracks format lifecycle stages and dispatches actionable Telegram digests with one-tap operator feedback.

[![CI](https://github.com/vprickrick/ArbitrageRadar/actions/workflows/ci.yml/badge.svg)](https://github.com/vprickrick/ArbitrageRadar/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Supabase-4169E1?logo=postgresql&logoColor=white)
![Pytest](https://img.shields.io/badge/Tests-120%2B%20Offline%20Pytest-0A9EDC?logo=pytest&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

## Live Output Preview

<p align="center">
  <img src="docs/assets/telegram-card-1.jpg" alt="Telegram outlier digest card showing 121.2x arbitrage score, 0-3s hook breakdown, and format archetype" width="270" />
  &nbsp;&nbsp;
  <img src="docs/assets/telegram-card-2.jpg" alt="Telegram digest card showing 20.2x outlier breakdown and recorded Approved operator feedback" width="270" />
  &nbsp;&nbsp;
  <img src="docs/assets/telegram-status.jpg" alt="Telegram interactive /status command showing active niches, targets, and 2-pass scan funnel metrics" width="270" />
</p>

<p align="center">
  <em>
    <b>Interactive Telegram Digest &amp; Bot:</b> Analyzed outlier cards surface the arbitrage ratio, niche-relative multiplier, 0–3s visual/text/spoken hook breakdown, clustered format archetype, execution-gap &amp; transferability scores, and recommended play—paired with one-tap <code>Approve</code> / <code>Noise</code> / <code>Mute Target</code> feedback controls and live <code>/status</code> funnel telemetry.
  </em>
</p>

<br />

<p align="center">
  <img src="docs/assets/supabase-schema.png" alt="Supabase PostgreSQL schema visualizer showing niches, watch_targets, creators, videos, formats, format_snapshots, scan_runs, and feedback_events" width="100%" />
</p>

<p align="center">
  <em>
    <b>Relational Persistence (Supabase PostgreSQL):</b> Analyzed videos, clustered format archetypes, rolling 7-day market-stage snapshots, scan run telemetry, and operator feedback events persist with composite uniqueness and partial queue indexes.
  </em>
</p>

---

## Architecture

ArbitrageRadar enforces **deterministic math before AI** across dual niche pools (`target` for direct out-execution; `donor` for cross-niche format porting):

```mermaid
flowchart TD
    A["Pass-1 Discovery<br/>(Apify / Offline JSON Fixtures)"] --> B["Strict Normalizers & Non-Video Filter<br/>(Skip TikTok Slideshows & Static IG Posts)"]
    B --> C["Pass-2 Creator Baseline & TTL Cache<br/>(Capped Recent-Post Median, 24h DB Cache)"]
    C --> D["Pure Deterministic Scoring Engine<br/>(Per-Niche Gates, Arbitrage Ratio, Ad-Suspect)"]
    D -->|Status: outlier & non-ad| E["Media Extraction Bridge<br/>(Direct URL / yt-dlp + ffmpeg Keyframes)"]
    E --> F["Multimodal LLM & Embedding Clustering<br/>(Strict JSON Schema + Lexical Fallback)"]
    F --> G["Supabase PostgreSQL<br/>(Videos, Formats, 7d Snapshots, Market Stages)"]
    D --> G
    G --> H["Daily Digest & Interactive Telegram Bot<br/>(Approve / Noise / Mute Target + /scan)"]
```

---

## Engineering Highlights & Edge Cases Solved

- **AST-Enforced Pure Scoring Engine (`src/scoring/`):** Zero network, database, or filesystem imports (verified by automated AST unit tests in `tests/test_video_scorer.py`). All thresholds load per niche from Postgres `niches`—never global view floors.
- **2-Pass Credit Guardrails:** Pass 1 enforces `max_candidates` and filters by per-niche `min_views` and `recency_days` before Pass 2 ever fetches creator baselines; Pass 2 enforces `max_creators_pass2`, a `CREATOR_CACHE_HOURS` DB cache, and resilient per-creator fault isolation.
- **TikTok Slideshow & Static Instagram Hygiene:** Detects and skips TikTok photo carousels (`isSlideshow`, `imagePost`, `/photo/` URLs, zero-duration streams) and Instagram static/sidecar posts before Pass 2 or `ffmpeg`, while computing Instagram creator baselines strictly from `videoPlayCount` / `videoViewCount`.
- **Platform-Aware Engagement Fallback:** When Instagram omits `sharesCount` (`shares is None` / `shares_available=False`), the pure scorer evaluates `comments / views` against a calibrated fallback ratio instead of falsely flagging organic Reels as `is_ad_suspect`.
- **Multimodal LLM & Pipeline Resilience:** Handles markdown-fenced JSON responses, retries HTTP `429`/`503` spikes with wide jittered exponential backoff (`Retry-After` aware) plus optional `LLM_FALLBACK_MODEL`, falls back to lexical clustering if embeddings fail, and isolates per-video failures so one bad download never aborts a scheduled sweep.
- **Idempotent Telegram Alerts & Feedback Loop:** Partial-indexed un-alerted queue prevents duplicate digests; inline callbacks (`Approve`, `Noise`, `Mute Target`) enforce strict user-ID allowlists, tolerate expired callback query IDs, and keep bot polling running past malformed updates.
- **120+ Offline Unit & Contract Tests:** Full pipeline coverage across normalizers, pure scoring math, market-stage transitions, mocked Apify/LLM/Telegram transports, idempotent SQL migrations, and non-destructive `--deactivate-missing` seeding.

---

## 3-Step Quickstart (Offline Mode — Zero API Keys Required)

Run the entire test suite and an end-to-end 2-pass fixture scan locally in under 60 seconds without any external accounts:

```bash
# 1. Clone and install with dev dependencies (Python 3.12+)
git clone https://github.com/vprickrick/ArbitrageRadar.git
cd ArbitrageRadar
python -m venv .venv && source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 2. Run the offline test suite (120+ tests, zero network calls)
pytest -q

# 3. Run an offline 2-pass scan against bundled TikTok/Instagram fixtures
python -m src.cli scan \
  --mode fixture \
  --niche visual-storytelling-donor \
  --reference-time 2026-12-23T00:00:00Z \
  --no-analyze
```

### Live Deployment (Optional)

1. Copy `.env.example` to `.env` and populate `DATABASE_URL`, `APIFY_API_TOKEN`, `LLM_API_KEY`, and `TELEGRAM_*` secrets.
2. Copy `config/niches.yaml` to `config/niches.local.yaml` (gitignored) to customize private target/donor pools.
3. Run migrations, seed, and execute a capped live sweep:
   ```bash
   python -m src.cli migrate
   python -m src.cli seed --config config/niches.local.yaml --deactivate-missing
   python -m src.cli scan --mode live --niche <your-slug> --max-candidates 15 --max-pass2 5 --analyze
   python -m src.cli digest --limit 5
   ```

---

## Project Layout

- `src/scoring/` — Pure deterministic baseline, arbitrage ratio, ad-suspect, and market-stage math.
- `src/scrapers/` — `ScraperAdapter` protocol, strict TikTok/Instagram normalizers, offline fixture adapter, and live Apify v2 adapter.
- `src/analyzer/` — Media download/keyframe extraction (`yt-dlp` + `ffmpeg`), OpenAI-compatible multimodal LLM client, embedding/lexical format clustering, and 7-day snapshot updater.
- `src/notifications/` & `src/bot/` — Async Telegram digest formatter/dispatcher, long-polling bot, and FastAPI webhook server.
- `migrations/` — Versioned, idempotent PostgreSQL DDL (`001`–`004`).
- `.github/workflows/` — Public offline `ci.yml` test runner and scheduled `daily_scan.yml` automation.

## License

Released under the [MIT License](LICENSE).
