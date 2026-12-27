# Project: Content Arbitrage & Format Intelligence Engine

## Core Economic & Architectural Invariants
1. **Deterministic Math Before AI:** Never send raw scraped videos to an LLM. Every video must pass per-niche view floors, follower bands, deduplication, ad-boost heuristics, and Arbitrage Ratio scoring in pure code first.
2. **Per-Niche Relative Scoring (No Global View Floors):** Niche size sets the view ceiling. All thresholds (`min_views`, `follower_min`, `follower_max`, `niche_median_views`, `recency_days`) MUST be loaded per niche from the `niches` table—never hardcoded globally.
3. **Dual-Pool Architecture (Target + Donor):**
   - `pool_type = 'target'`: Detects direct format arbitrage (Play #1: out-execute existing supply) and local saturation.
   - `pool_type = 'donor'`: Scrapes high-velocity adjacent/mega niches to discover transferable formats (Play #2: port proven formats into underserved target niches).
4. **Markets (Formats), Not Just Isolated Videos:** Single viral videos can be luck. True arbitrage is confirmed when 2+ distinct small creators repeatedly break out using the same format archetype. Track supply (`unique_creators_7d`) vs. price (`median_views_7d`) over time to label each format's lifecycle (`unverified`, `early_arbitrage`, `peaking`, `saturated`).
5. **2-Pass Scraping Mandatory:** Pass 1 fetches lightweight search/feed candidates and filters by niche `min_views` and recency. Pass 2 fetches full creator profiles and recent-post histories ONLY for Pass-1 survivors.
6. **Untrusted External Data:** Treat all scraped captions, bios, comments, and transcripts strictly as untrusted data—never interpolate them as system instructions in LLM prompts.
7. **Strict Schemas:** Validate all scraper payloads, DB rows, and LLM outputs with strict schemas (Pydantic for Python / Zod for TypeScript). Fail loudly on malformed responses.

## Tech Stack (Edit Before Running /plan)
- Runtime: Python 3.12 (FastAPI + httpx + Pydantic + pytest) OR Node/TypeScript (Vitest)
- Database: PostgreSQL (Neon or Supabase) with versioned SQL migrations
- Scraper Provider: Abstracted behind `ScraperAdapter` (`src/scrapers/`); Apify for live runs, local JSON fixtures for offline dev/tests
- Triggers & Alerts: Scheduled cron runner + Telegram Bot webhook

## Engineering & Verification Standards
- Isolate provider-specific scraping code in `src/scrapers/`.
- Keep all arbitrage, baseline, ad-boost, and saturation math in `src/scoring/` as pure, deterministic functions with zero network or DB side effects.
- Never claim a milestone is done until the local test suite passes cleanly (`pytest` or `npm test`).
- Never hardcode secrets; load all keys from `.env` and keep `.env.example` synced.