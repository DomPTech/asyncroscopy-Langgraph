# Factory development log: summary

Run `20261217-c2-disc-walk`, started 2026-12-16 to 2026-12-17, model `gemma-4-31b-it` (Google AI Studio).
Development seeds 1-5, holdout seeds 101-105, at most 8 candidates per task.

| Task | Status | Iterations | LLM calls | Tokens read | Tokens written | Twin time (s) | Model time (s) | Final success rate |
|---|---|---|---|---|---|---|---|---|
| center_c2_aperture | holdout_passed | 5 | 31 | 293,831 | 33,319 | 288.7 | 9116.6 | 5/5 holdout |
| eucentric_height | holdout_passed | 5 | 18 | 171,046 | 12,041 | 212.5 | 13493.2 | 5/5 holdout |
| find_particles | holdout_passed | 2 | 13 | 106,521 | 5,890 | 202 | 5460.9 | 5/5 holdout |
| raster_count | holdout_passed | 2 | 12 | 76,609 | 3,172 | 967.6 | 3149.9 | 5/5 holdout |
| tem_autofocus | holdout_passed | 5 | 15 | 84,544 | 6,187 | 178.9 | 10308.5 | 5/5 holdout |

Each task's page (`<task>.md`) lists every attempt and why it failed. The JSON files hold the full records.
