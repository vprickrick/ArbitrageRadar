---
trigger: model_decision
description: "Apply when writing PostgreSQL migrations, database queries, or deterministic arbitrage/saturation scoring functions."
---

# Database & Scoring Rules
1. Every table migration must be idempotent or strictly versioned in `migrations/`.
2. Enforce composite unique constraints on `(platform, video_id)` in `videos` and `(platform, creator_id)` in `creators`.
3. Never divide by zero in ratio formulas: clamp `max(followers, median_recent_views, 1)` and `max(niche_median_views, 1)`.
4. When computing `median_recent_views` over a creator's last 10–15 posts:
   - Exclude the top 2 outliers when `len(posts) >= 5`.
   - If `len(posts) < 5`, compute the median of all available posts without dropping outliers, and flag `low_sample_baseline = True`.
5. Keep all scoring thresholds parameterized via a `NicheConfig` object so unit tests can inject deterministic fixtures without touching the database.