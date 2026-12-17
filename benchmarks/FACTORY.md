# Skill factory for challenge 3.13

A model writes all five skills. It wires a workflow from instrument roles (`stage.move`, `acquire.scan`) and tested steps (`image_shift`, `size_particles`), and the factory exports the workflow as one plain Python file. The files use no LLM, no network and no `twin.*` call.

| Hand-in | Where |
|---|---|
| Skills | `skills/` |
| Factory loop | `benchmarks/factory.py` |
| Prompts | `benchmarks/requests_tasks.json`, `rules` in `workflow_server/authoring/model_writes_workflows.py`, the guide `workflow_server/authoring/guides/write_a_workflow.md` |
| LLM | Gemma 4 31B, through Google AI Studio (`gemma-4-31b-it`) for four skills and on our own GPU with Ollama (`gemma4:31b`) for find_particles |
| Logs of each run | `benchmarks/logs/factory/`, with one summary table per run |

## How it works

1. **Draft.** The model gets the request, searches the roles and steps, and saves a draft. Every workflow that we already had is hidden from it. A checker refuses a graph that cannot run and says what is wrong.
2. **Run.** The model tries its draft on the twin. Then the organisers' scorer runs the exported file on seeds 1 to 5.
3. **Repair.** The result of each seed goes back to the model, with its best draft so far. It can write at most 8 drafts.
4. **Stop.** When all five seeds pass, the file is frozen and scored once on seeds 101 to 105. Nobody edits a draft.

## Results

| Task | Drafts | LLM calls | Tokens in / out | Twin time | Holdout | Passed, seeds 100-104 | Mean time |
|---|---|---|---|---|---|---|---|
| tem_autofocus | 5 | 15 | 85k / 6k | 179 s | 5 of 5 | 5 of 5 | 10.4 s |
| eucentric_height | 5 | 18 | 171k / 12k | 213 s | 5 of 5 | 5 of 5 | 14.4 s |
| center_c2_aperture | 5 | 31 | 294k / 33k | 289 s | 5 of 5 | 5 of 5 | 19.6 s |
| find_particles | 1 | 6 | 60k / 4k | 182 s | 5 of 5 | 5 of 5 | 16.0 s |
| raster_count | 2 | 12 | 77k / 3k | 968 s | 5 of 5 | 5 of 5 | 15.4 s |

**The score is 0.952 on seeds 100 to 104**, with 25 of 25 runs passed (scorer: MLM3_Challenges `e87da64`). find_particles also passed 10 of 10 on seeds 200 to 209, which no earlier run had used. These runs used EDMORE `4d8f5d6`, with the exact stage moves that the scorer sets for find_particles and raster_count.

## What was hard

- **The method.** The requests give the measurement method as numbered steps. Given only the goal, Gemma passed tem_autofocus and none of the other four. gpt-4.1-mini passed none of 124 trials from an empty library.
- **Valid graphs.** Most failed drafts were refused by the checker or lost to a tool call that was not valid JSON.
- **The hosted model.** Timeouts and busy replies from Google AI Studio cost four whole drafts. On our own GPU a draft took about a minute.

## What the numbers show

With the method in the request, a mid-sized open model needs 1 to 5 drafts per skill. The model did the wiring and the debugging, and people supplied the physics. The full trials are in `benchmarks/RESULTS.md`.
