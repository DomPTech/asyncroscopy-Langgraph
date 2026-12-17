# agent_skills

An optional extra: skills for the agents of the workflow server. They play no part in the challenge requirements or
the submission; a workflow with an agent in it cannot be exported or proven for a task.

Skills for agents, one Markdown file each, in any subfolder (`tem`, `stem`, `shared`; the folders only sort them).

```markdown
---
name: check_focus_drift
description: Say if the focus drifted since the last measurement.
inputs: {defocus_m: {type: number, unit: m}}
answer: {drifted: {type: boolean}}
tools: [optics.focus]
---
How to do the task.

## Lessons
- What past runs taught.

<!-- timeline: one line per run, newest last; not part of the skill -->
- 2026-12-16 14:02 | run 3fa2c1 | check | answered | {"drifted": false}
```

The file name is the skill's name. Everything above the marker is the skill and is hashed; each run adds one line below it.
Serve the folder with `python -m agent_skills --folder agent_skills --port 8018`. The server offers each skill as an MCP prompt,
and the tools `list_skills`, `save_skill` and `add_outcome`.
