# Factory development log: summary

Run `20261217-165912`, started 2026-12-17T16:59:12-0500, model `gemma4:31b` (Ollama, local, http://127.0.0.1:11434).
Development seeds 1-5, holdout seeds 101-105, at most 8 candidates per task.

| Task | Status | Iterations | LLM calls | Tokens read | Tokens written | Twin time (s) | Model time (s) | Final success rate |
|---|---|---|---|---|---|---|---|---|
| find_particles | holdout_passed | 1 | 6 | 60,484 | 3,705 | 182.3 | 57 | 5/5 holdout |

Each task's page (`<task>.md`) lists every attempt and why it failed. The JSON files hold the full records.
