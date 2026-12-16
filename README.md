# workflow_server

An agent self-expanding library of microscope workflows that are deployable on any instrument MCP server and runnable via an MCP server.

A workflow is a graph of steps. It is stored as JSON in a SQLite database and runs as a LangGraph. A node of the graph is one of these:

- `act` or `read`: a microscope role, such as `optics.focus` or `acquire.image`.
- `step`: a tested calculation, such as `contrast`, `image_shift` or `particles`.
- `tool`: any tool of a connected MCP server
- `agent`: a language model with specific skills based on the task
- `workflow`: another workflow nested inside a larger one

## How it fits together

![The user works through a GUI, CLI, LLM agent, Jupyter notebook or Python script. These reach the workflow MCP server and the MCP server, which drive the microscope through PyTango devices for the scan, stage, microscope, aberration corrector and EELS. Data goes back to the user through a Tiled data server.](docs/images/system_overview.png)

The workflow MCP server sits between the user's interfaces and the microscope. In the case of [asyncroscopy](https://github.com/pycroscopy/asyncroscopy)
 which provides 2 digital twin MCPs and a physical ThermoFisher Spectra 300 MCP the microscope's parts are PyTango devices. This allows for vendor-neutral control of scientific instruments. Acquired data then goes to a Tiled data server and back to the user and agent.

![Inside the workflow MCP server: the Author, Run and Search tools; workflows stored in SQLite; a run queue that feeds the LangGraph engine; domain-specific agents and nested LangGraphs as nodes; and roles and tools that reach the instrument through a direct adapter or other MCP servers through an MCP adapter.](docs/images/workflow_server.png)

Inside the server:

- The server offers three groups of tools: write a workflow (Author), run it (Run) and find a workflow (Search). Workflows are stored in SQLite.
- Runs go through a run queue to the LangGraph engine.
- The engine runs domain-specific agents and nested workflows as nodes.
- Roles and tools reach the instrument's own API through a direct adapter, or other MCP servers through an MCP adapter.

## Install

```
uv sync
uv sync --all-extras
```

## Configure

A YAML file names the servers to connect to.

## Start the workflow server

```
uv run startup_scripts/run_workflow_server.py 
```