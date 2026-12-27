-- Migration 001: Core Phase 1 Schema (Idempotent)

CREATE TABLE IF NOT EXISTS schema_migrations (
    version text PRIMARY KEY,
    applied_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS niches (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    slug text NOT NULL UNIQUE,
    name text NOT NULL,
    pool_type text NOT NULL CHECK (pool_type IN ('target', 'donor')),
    min_views bigint NOT NULL CHECK (min_views >= 0),
    follower_min bigint NOT NULL CHECK (follower_min >= 0),
    follower_max bigint NOT NULL CHECK (follower_max >= follower_min),
    niche_median_views bigint NOT NULL CHECK (niche_median_views >= 1),
    recency_days integer NOT NULL CHECK (recency_days > 0),
    min_arbitrage_ratio numeric(10, 4) NOT NULL CHECK (min_arbitrage_ratio > 0),
    min_engagement_rate numeric(10, 6) NOT NULL CHECK (min_engagement_rate >= 0 AND min_engagement_rate <= 1),
    active boolean NOT NULL DEFAULT true,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_niches_pool_active
    ON niches (pool_type, active)
    WHERE active = true;

CREATE TABLE IF NOT EXISTS watch_targets (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    niche_id bigint NOT NULL REFERENCES niches(id) ON DELETE CASCADE,
    platform text NOT NULL CHECK (platform IN ('tiktok', 'instagram', 'youtube_shorts')),
    target_type text NOT NULL CHECK (target_type IN ('keyword', 'hashtag', 'sound', 'creator')),
    query_value text NOT NULL,
    active boolean NOT NULL DEFAULT true,
    created_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT watch_targets_niche_platform_type_query_key
        UNIQUE (niche_id, platform, target_type, query_value)
);

CREATE INDEX IF NOT EXISTS idx_watch_targets_niche_id
    ON watch_targets (niche_id);

CREATE INDEX IF NOT EXISTS idx_watch_targets_active_platform
    ON watch_targets (niche_id, platform)
    WHERE active = true;

CREATE TABLE IF NOT EXISTS creators (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    platform text NOT NULL CHECK (platform IN ('tiktok', 'instagram', 'youtube_shorts')),
    creator_id text NOT NULL,
    handle text NOT NULL,
    follower_count bigint NOT NULL CHECK (follower_count >= 0),
    median_recent_views bigint CHECK (median_recent_views IS NULL OR median_recent_views >= 0),
    low_sample_baseline boolean NOT NULL DEFAULT false,
    last_checked_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT creators_platform_creator_id_key UNIQUE (platform, creator_id)
);

CREATE INDEX IF NOT EXISTS idx_creators_platform_handle
    ON creators (platform, handle);

CREATE TABLE IF NOT EXISTS formats (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    slug text NOT NULL UNIQUE,
    name text NOT NULL,
    archetype text NOT NULL,
    hook_pattern text,
    barrier_to_entry text NOT NULL DEFAULT 'unknown'
        CHECK (barrier_to_entry IN ('low', 'medium', 'high', 'unknown')),
    market_stage text NOT NULL DEFAULT 'unverified'
        CHECK (market_stage IN ('unverified', 'early_arbitrage', 'peaking', 'saturated')),
    first_seen_at timestamptz NOT NULL DEFAULT now(),
    last_seen_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_formats_market_stage_last_seen
    ON formats (market_stage, last_seen_at DESC);

CREATE TABLE IF NOT EXISTS videos (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    platform text NOT NULL CHECK (platform IN ('tiktok', 'instagram', 'youtube_shorts')),
    video_id text NOT NULL,
    creator_fk bigint NOT NULL REFERENCES creators(id) ON DELETE RESTRICT,
    niche_id bigint NOT NULL REFERENCES niches(id) ON DELETE RESTRICT,
    format_id bigint REFERENCES formats(id) ON DELETE SET NULL,
    views bigint NOT NULL CHECK (views >= 0),
    likes bigint NOT NULL DEFAULT 0 CHECK (likes >= 0),
    comments bigint NOT NULL DEFAULT 0 CHECK (comments >= 0),
    shares bigint NOT NULL DEFAULT 0 CHECK (shares >= 0),
    posted_at timestamptz NOT NULL,
    raw_url text NOT NULL,
    arbitrage_ratio numeric(18, 4),
    niche_relative_ratio numeric(18, 4),
    is_ad_suspect boolean NOT NULL DEFAULT false,
    execution_gap_score smallint CHECK (execution_gap_score IS NULL OR execution_gap_score BETWEEN 1 AND 10),
    transferability_score smallint CHECK (transferability_score IS NULL OR transferability_score BETWEEN 1 AND 10),
    recommended_play text CHECK (
        recommended_play IS NULL
        OR recommended_play IN ('play1_outexecute', 'play2_port', 'play3_scale')
    ),
    status text NOT NULL DEFAULT 'candidate'
        CHECK (status IN ('candidate', 'outlier', 'analyzed', 'approved', 'noise')),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT videos_platform_video_id_key UNIQUE (platform, video_id)
);

CREATE INDEX IF NOT EXISTS idx_videos_creator_fk
    ON videos (creator_fk);

CREATE INDEX IF NOT EXISTS idx_videos_niche_id
    ON videos (niche_id);

CREATE INDEX IF NOT EXISTS idx_videos_format_id
    ON videos (format_id)
    WHERE format_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_videos_niche_status_posted
    ON videos (niche_id, status, posted_at DESC);

CREATE INDEX IF NOT EXISTS idx_videos_format_niche_posted
    ON videos (format_id, niche_id, posted_at DESC)
    WHERE format_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS format_snapshots (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    format_id bigint NOT NULL REFERENCES formats(id) ON DELETE CASCADE,
    niche_id bigint NOT NULL REFERENCES niches(id) ON DELETE CASCADE,
    snapshot_date date NOT NULL,
    unique_creators_7d integer NOT NULL CHECK (unique_creators_7d >= 0),
    outlier_videos_7d integer NOT NULL CHECK (outlier_videos_7d >= 0),
    median_views_7d bigint NOT NULL CHECK (median_views_7d >= 0),
    market_stage text NOT NULL
        CHECK (market_stage IN ('unverified', 'early_arbitrage', 'peaking', 'saturated')),
    created_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT format_snapshots_format_niche_date_key
        UNIQUE (format_id, niche_id, snapshot_date)
);

-- format_id FK is covered by the leading column of format_snapshots_format_niche_date_key
CREATE INDEX IF NOT EXISTS idx_format_snapshots_niche_date
    ON format_snapshots (niche_id, snapshot_date DESC);

CREATE TABLE IF NOT EXISTS scan_runs (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    trigger_type text NOT NULL CHECK (trigger_type IN ('scheduled', 'manual')),
    niche_id bigint REFERENCES niches(id) ON DELETE SET NULL,
    status text NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'completed', 'failed', 'partial')),
    items_scraped_pass1 integer NOT NULL DEFAULT 0 CHECK (items_scraped_pass1 >= 0),
    items_enriched_pass2 integer NOT NULL DEFAULT 0 CHECK (items_enriched_pass2 >= 0),
    outliers_flagged integer NOT NULL DEFAULT 0 CHECK (outliers_flagged >= 0),
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz
);

CREATE INDEX IF NOT EXISTS idx_scan_runs_niche_id
    ON scan_runs (niche_id)
    WHERE niche_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_scan_runs_started_at
    ON scan_runs (started_at DESC);
