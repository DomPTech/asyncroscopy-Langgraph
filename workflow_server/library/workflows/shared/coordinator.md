# coordinator

A general agent with no task of its own. Put it in a workflow as an agent node and name a skill in the same node:

```json
"check": {"agent": "coordinator", "skill": "check_defocus", "with": {"defocus_m": "{measure.defocus_m}"}}
```

The node then has the skill's inputs and answer. The agent gets its own rules and model, the skill's instructions, and the tools of both. Any agent in the library can be a skill. This keeps one model setup for many small judging and checking tasks.
