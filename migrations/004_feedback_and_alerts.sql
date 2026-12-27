-- Migration 004: Phase 4 Alert Delivery, Telegram Message Tracking & Feedback Loop (Idempotent)

ALTER TABLE videos
    ADD COLUMN IF NOT EXISTS watch_target_id bigint REFERENCES watch_targets(id) ON DELETE SET NULL,
    ADD COLUMN IF NOT EXISTS alerted_at timestamptz,
    ADD COLUMN IF NOT EXISTS telegram_message_id bigint;

-- Partial FK index for watch_target_id on videos
CREATE INDEX IF NOT EXISTS idx_videos_watch_target_id
    ON videos (watch_target_id)
    WHERE watch_target_id IS NOT NULL;

-- Partial index for fast lookup by Telegram message ID
CREATE INDEX IF NOT EXISTS idx_videos_telegram_message_id
    ON videos (telegram_message_id)
    WHERE telegram_message_id IS NOT NULL;

-- Partial index matching the Phase 4 un-alerted analyzed outlier queue
CREATE INDEX IF NOT EXISTS idx_videos_alert_queue
    ON videos (analyzed_at DESC, id ASC)
    WHERE status = 'analyzed'
      AND is_ad_suspect = false
      AND is_one_off_luck = false
      AND alerted_at IS NULL;

-- Track watch target signal quality counters
ALTER TABLE watch_targets
    ADD COLUMN IF NOT EXISTS noise_count integer NOT NULL DEFAULT 0 CHECK (noise_count >= 0),
    ADD COLUMN IF NOT EXISTS approved_count integer NOT NULL DEFAULT 0 CHECK (approved_count >= 0);

-- Operator feedback audit log (approve / noise / mute_target)
CREATE TABLE IF NOT EXISTS feedback_events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    video_id bigint REFERENCES videos(id) ON DELETE CASCADE,
    watch_target_id bigint REFERENCES watch_targets(id) ON DELETE SET NULL,
    telegram_user_id bigint NOT NULL,
    action text NOT NULL CHECK (action IN ('approve', 'noise', 'mute_target')),
    created_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT feedback_events_target_or_video_chk
        CHECK (video_id IS NOT NULL OR watch_target_id IS NOT NULL)
);

CREATE INDEX IF NOT EXISTS idx_feedback_events_video_id
    ON feedback_events (video_id)
    WHERE video_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_feedback_events_watch_target_id
    ON feedback_events (watch_target_id)
    WHERE watch_target_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_feedback_events_created_at
    ON feedback_events (created_at DESC);
