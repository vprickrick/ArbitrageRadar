-- Migration 003: Phase 3 Direct Media & Subtitle URLs for Media Download Bridge (Idempotent)

ALTER TABLE videos
    ADD COLUMN IF NOT EXISTS media_url text,
    ADD COLUMN IF NOT EXISTS subtitle_url text;
