# workflow_server

A library of microscope workflows, served to agents over MCP.

A workflow is a graph of steps. It is stored as JSON in a SQLite database and runs as a LangGraph. A node of the graph is one of these:

- `act` or `read`: a microscope role, such as `optics.focus` or `acquire.image`. Roles use metres, radians and seconds, check their limits, and check that a setting arrived.
- `step`: a tested calculation, such as `contrast`, `image_shift` or `particles`.
- `tool`: any tool of a connected MCP server, named `server.tool`.
- `agent`: a language model with one skill, a short list of tools and an answer with fixed names and types. Edges can branch on the answer.
- `workflow`: another whole workflow.

A workflow without agents runs the same steps every time, without a language model.

## Install

```
pip install -e ".[test]"
pip install -e ".[gui]"
pip install -e ".[notebooks]"
```

The second line adds the workflow server window. The third adds what the notebooks need. The EDMORE twin's AutoScript client comes with EDMORE. Do not add it to this repository.

## Configure

A YAML file names the servers to connect to, which one is the microscope, and the models. `configs/workflows_mcp.yaml` is an example:

```yaml
mcp: {name: workflow_server, http_host: 127.0.0.1, http_port: 8006}
microscope: autoscript
servers:
  autoscript: {autoscript: "127.0.0.1:7524"}
  edmore_mcp: {url: "http://127.0.0.1:8010/mcp", exclude: ["twin_*"]}
  asyncroscopy_mcp: {url: "http://127.0.0.1:8200/mcp"}
  pytemlib: {url: "http://127.0.0.1:8003/mcp"}
app: ""
agent: {model: gemma4:31b}
search: {model: nomic-embed-text}
```

- `servers`: an AutoScript microscope or simulator by `autoscript: HOST:PORT`, or MCP servers by `url`. AutoScript directly is the fastest, because each role is one call. The MCP servers of EDMORE and asyncroscopy give the same workflows through their tools. Every server listed is connected when it is running and skipped when it is not, and the next call tries again; `enabled: false` leaves one out. `exclude` hides tools by name. `token_env` names an environment variable that holds a token.
- `microscope`: the server whose tools become the roles. The tools of a second microscope are not offered, so one workflow cannot drive two instruments.
- `app`: the Angstrom database. When it is set, the servers saved in Angstrom are connected too.
- `agent`: the model for agent nodes. A `url` that ends in `/v1` is an OpenAI-compatible server; the default is Ollama on this computer. `key_env` names the variable that holds a key.
- `search`: the embedding model for `find_nodes`. Without it, the search uses words only and says so.

## Start the workflow server

Start the microscope first, from its own repository: the EDMORE twin (`python -m tem_twin3` in EDMORE's `vendor/talos-twin`, AutoScript on port 7524), a real instrument, or asyncroscopy's MCP server. This repository does not start them. Then:

```
python startup_scripts/run_workflow_server.py --yaml configs/workflows_mcp.yaml
```

It starts the workflow MCP server at `http://127.0.0.1:8006/mcp`. `startup_guis/workflow_server_gui.py` does the same in a window: it edits the config, starts and stops the server, and shows the connected servers and their roles.

## Use it from the GUI

The coordination agent in the GUI calls these tools:

- `find_nodes`: search workflows, agents, roles, steps and tools by meaning and by words.
- `view_workflow`: read a workflow, or the manual `write_a_workflow`.
- `draft_workflow`: check, create, patch or delete a workflow or an agent.
- `run_workflow`, `workflow_status`, `stop_workflow`, `list_runs`.
- `connected_servers`: the servers in use, and which one is the microscope.

Angstrom also calls `set_connected_servers` with the servers that are connected in it, so their tools become nodes. Its model cannot call that tool.

## Use it from Python or the command line

```python
from workflow_server import Connected, Library, Model, read_settings

settings = read_settings("configs/workflows_mcp.yaml")
library = Library()
scope = Connected(settings, library)
record = library.workflow("tem_autofocus").run(scope)
print(record["status"], record["outputs"], record["error"])
record = library.workflow("focus_until_good").run(scope, model=Model(settings.agent))
scope.close()
```

```
workflow_server --config configs/workflows_mcp.yaml find bring the image into focus
workflow_server --config configs/workflows_mcp.yaml run tem_autofocus
workflow_server --config configs/workflows_mcp.yaml serve
```

The database is `~/.workflow_server/workflows.db`, or `WORKFLOW_SERVER_DB`. It keeps every version of every workflow, every run, and the fixes that worked.

## Give an agent node a skill

An agent is a language model with one task, a few tools and a fixed answer. Any agent in the library can also be a skill for another agent. Name it in the node:

```json
"check": {"agent": "coordinator", "skill": "check_defocus", "with": {"defocus_m": "{measure.defocus_m}"}}
```

The node takes the skill's inputs and answer, so edges can branch on `check.accepted`. The agent runs with its own model and rules, then the skill's instructions, and it may use the tools of both. One general `coordinator` agent can then do many small checks, each written once as a skill.

The library ships `coordinator` and one skill, `check_defocus`. That skill measures the defocus again with `measure_defocus` and accepts the first value only when the two agree within 50 nm. A node that names its own agent as its skill is refused. So is a skill that is a workflow. The run is refused up front when the microscope lacks a role that the skill needs.

## Export skill files for challenge 3.13

Challenge 3.13 takes one Python file per task, which may use only AutoScript, numpy, scipy and scikit-image. `workflow_server export` writes them:

```
workflow_server export skills
python -m mlm3.skills skills --seeds 5
```

The second line is the organisers' scorer; run it in their repository. Each file holds the workflow's JSON, the library's roles, expressions and steps, the direct AutoScript scope and `standalone.Runner`, which runs a workflow without LangGraph. The files are copied together in a fixed order, and nothing in them is written by a model. `skills/export.json` lists the hash of each file and of each source.

- Agents and tools of other servers are refused, because a skill file runs alone.
- Only a microscope whose server calls itself a twin is accepted.
- The task's units are converted in `workflow_server/challenge.py` only. The scorer gives nanometres; the workflows use metres.
- `tests/test_export.py` runs each workflow through LangGraph and through its file, on two copies of a fake microscope, and checks that both make the same calls and give the same outputs. It also loads a file with workflow_server and LangGraph blocked.

Do not edit the files in `skills/`. Change the workflow or the source and export again.

## Let a model write a task workflow

`benchmarks/factory.py` runs the seven-stage factory of OUTLINE.md for a challenge task. A model writes a workflow through the library server, and the factory exports it. The organisers' scorer then checks the file on development seeds, and the factory sends the results back for repair, up to 8 candidates. A candidate that passes every development seed is frozen and scored once on the holdout seeds 101–105. On 15 December the factory's tem_autofocus, written by Gemma 4 31B, passed all five holdout seeds; see `benchmarks/RESULTS.md`.

## Notebooks

`notebooks/` goes end to end for the challenge tasks, one notebook per task: `01_tem_autofocus`, `02_eucentric_height`, `03_center_c2_aperture`, `04_find_particles` and `05_raster_count`.

The notebook removes the target workflow and its callers from a temporary library. The model can search, read and draft. The notebook runs the exported Python file on the local EDMORE TEM twin using the organizers’ seed setup and checks. This changes simulated specimen, stage and optical settings.

A verified pass requires error-free execution and passing measurements on every development seed. Alignment tasks also need at least one start outside tolerance. A failed candidate gets one repair on the same seeds. The notebook shows the graph changes and freezes only passing bytes under `outputs/notebooks/<run>/frozen/`. This is a development result. Holdout seeds remain separate.

Each run writes `record.json` with exactly five fields. `task` names the skill. `execution_success` describes runtime completion of the final candidate. `initial_values` stores the starting measurements or requested parameters by attempt and seed. `repair_used` tracks whether repair was attempted. `scientific_reasoning` gives the measured results, failure reasons and verdict by attempt.

Choose the model in the first code cell. Set `TWIN_AUTOSCRIPT` (default `127.0.0.1:7524`) and `MLM3_CHALLENGES` (default `../../MLM3_Challenges`) before you start Jupyter, or edit the same cell.

## Safety

Workflows written by agents run on the microscope without a separate approval here. An instrument's own server still applies its approvals and limits. The server has no login and listens on this computer only. A workflow checks its settings after it sets them, has a limit on every loop and on its time, and puts back the settings listed under `restore`, also after an error or a stop.

## Test

```
pytest
```

Tests that need a simulator are skipped, and say so, until you give an address:

- `WORKFLOW_SERVER_TEST_MCP`: the MCP address of an asyncroscopy digital twin.
- `WORKFLOW_SERVER_TWIN`: the AutoScript address of an EDMORE twin, such as `127.0.0.1:7524`.
- `WORKFLOW_SERVER_TEST_EDMORE`: the MCP address and the AutoScript address of an EDMORE twin, separated by a comma.

`benchmarks/score_twin.py` scores workflows with the organisers' scorer for hackathon challenge 3.13. `benchmarks/author_with_model.py` lets a model (Ollama, or an OpenAI-compatible API with `--url` and `--key-env`) write and run workflows from the requests in `benchmarks/requests*.json`. Results are in [benchmarks/RESULTS.md](benchmarks/RESULTS.md).
