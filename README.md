# Asyncroscopy LangGraph

This is a framework to build, run and reuse electron microscopy workflows with LangGraph. This repository provides a workflow library and an MCP server that lets agents discover, build, test and run workflows against connected microscope servers.

These workflows combine microscope operations, image-processing steps, external MCP tools, and optional agent decisions, and can include branching, loops and nested workflows. Once generated, workflows without agent nodes can run without an LLM. Microscope adapters map common roles onto available tools so workflows can be reused across compatible servers when they provide the required capabilities.

The project also exports Python skills for [MLM3 challenge 3.13](https://github.com/christophys/MLM3_Challenges/tree/main/skill_factory).

## Getting started

Python 3.12 or newer is required.

```bash
uv sync
```

Start a microscope server or simulator separately and select it as `microscope` in a YAML file. The commands below use [`configs/autoscript.yaml`](configs/autoscript.yaml), which selects an EDMORE twin through direct AutoScript at `127.0.0.1:7524`. This requires the AutoScript client supplied by EDMORE; direct AutoScript access accepts twins only.

To use an [Asyncroscopy](https://github.com/pycroscopy/asyncroscopy) MCP server instead, configure its address and select it as the microscope, as in [`configs/write_with_model_asyncroscopy.yaml`](configs/write_with_model_asyncroscopy.yaml). See [`configs/`](configs/) for more examples.

Start the workflow server:

```bash
uv run workflow-server --config configs/autoscript.yaml serve
```

With the example configuration, the MCP endpoint is `http://127.0.0.1:8006/mcp`. Connect an MCP client or agent to this endpoint to search the library, inspect or draft workflows, and run them. Configure the model under `agent` if using agent nodes; deterministic workflows do not require one.

The command line can also search and run workflows:

```bash
uv run workflow-server --config configs/autoscript.yaml find bring the image into focus
uv run workflow-server --config configs/autoscript.yaml run tem_autofocus
uv run workflow-server --help
```

## Other interfaces

- Install the GUI extras with `uv sync --extra gui` and run `uv run startup_guis/workflow_server.py` for a window to configure and start the server.
- Install the notebooks extras with `uv sync --extra notebooks` and run the notebooks in `notebooks/` for challenge workflows and comparisons between microscope servers.
- Run `uv run valency` for the optional literature-assisted authoring flow with operator approval. See [`valency/`](valency/README.md) for server and credential setup.
- Configure `skills: {folder: agent_skills}` in the YAML config files to use the optional agent skills in the workflow server, or serve them separately as described in [`agent_skills/`](agent_skills/README.md).

## MLM3 challenge 3.13

The [`skills/`](skills/) folder contains standalone exports for MLM3 challenge 3.13. Export and scoring details, results, and limitations are in [`benchmarks/FACTORY.md`](benchmarks/FACTORY.md) and [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md). The challenge scorer and EDMORE twin are external dependencies.