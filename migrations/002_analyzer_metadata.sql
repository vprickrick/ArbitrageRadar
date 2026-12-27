-- Migration 002: Phase 2 Multimodal Analyzer Metadata & Queue Indexes (Idempotent)

ALTER TABLE videos
    ADD COLUMN IF NOT EXISTS is_one_off_luck boolean NOT NULL DEFAULT false,
    ADD COLUMN IF NOT EXISTS analysis_payload jsonb,
    ADD COLUMN IF NOT EXISTS analyzed_at timestamptz;

-- Partial index matching the Phase 2 worker queue: status = 'outlier' AND is_ad_suspect = false
CREATE INDEX IF NOT EXISTS idx_videos_outlier_queue
    ON videos (niche_id, posted_at DESC)
    WHERE status = 'outlier' AND is_ad_suspect = false;

-- Partial composite index accelerating 7-day rolling format snapshot aggregations
CREATE INDEX IF NOT EXISTS idx_videos_format_niche_analyzed_posted
    ON videos (format_id, niche_id, posted_at DESC)
    WHERE format_id IS NOT NULL
      AND is_ad_suspect = false
      AND status IN ('analyzed', 'approved');
