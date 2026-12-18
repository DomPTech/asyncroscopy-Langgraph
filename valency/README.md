# Claude and Valency Bond from the terminal

Run from the root of this checkout with Python 3.12 or newer. Start your existing Asyncroscopy MCP server using your lab's normal procedure. The default address is `http://127.0.0.1:8000/mcp`, matching [the Spectra configuration](../configs/spectra300.yaml). Verify the instrument selected in Asyncroscopy before proceeding.

## Set up once

```powershell
python -m pip install -e .
```

The terminal prompts for missing credentials. Paste the [Valency access token](https://hub.valency.io/connect?client=api) without its label or a Bearer prefix. A full run also asks for your Claude API key and workspace ID. Skip the workspace ID only if your key allows it. The two secret prompts hide pasted text. Entries last for this command only.

You can also supply `VALENCY_TOKEN`, `ANTHROPIC_API_KEY` and `ANTHROPIC_WORKSPACE_ID` through the environment. Leave `MICROSCOPE_API_KEY` unset unless your existing endpoint uses a bearer token.

## Discover available tools

On Windows, use `--popup` to enter credentials in separate masked fields. The Claude API key field always opens empty, even when an environment key exists. Copy each value separately and click **Paste** next to its field, then **Connect**. The scientific task and approval prompts stay in the terminal. Cancel closes the dialog without starting a run.

```powershell
python -m valency --popup --check
python -m valency --popup
```

On Windows, `--clipboard` accepts the Valency token and, for full runs, a missing Claude API key. Copy each credential when prompted and press Enter to read it from the clipboard, or paste directly into the hidden prompt. In the popup, Ctrl+V or Paste replaces the whole field even if a key is already filled in.

```powershell
python -m valency --check
```

For an Asyncroscopy particle twin running on port 8200, use its port for both commands. Substitute the port printed by your MCP server.

```powershell
python -m valency --microscope particles --port 8200 --check
python -m valency --microscope particles --port 8200
```

This lists microscope roles and supported Bond tools. It does not test Claude inference, start an acquisition or search papers. Use `--port` to select a different local MCP port. `--microscope` labels the connection. Changing the label alone does not switch devices. The scanner size fallback is 512 pixels and can be changed with `--scan-size`.

## Run a task

```powershell
python -m valency "Design a TEM autofocus workflow using the available instrument controls."
```

Use `--model` or `ANTHROPIC_MODEL` to choose a model available to your organization. The default is `claude-sonnet-4-6`. Omit the task to enter it interactively.

Claude receives your task and the available roles, then searches Valency Bond for relevant papers before drafting. A source listing alone does not qualify. Claude chooses the query and builds a new graph from instrument controls and individual processing steps. Review its citations and rationale. A completed search does not guarantee relevant evidence. The runner sends your request, available roles and planning tool replies to Claude. Bond receives literature queries. Use only information approved for these services.

Review the device, graph, settings, units and expected effects. A new draft has no benchmark proof. Only workflows that can run without further model decisions are eligible for execution.

Type the displayed approval phrase to run once. Press Enter to cancel. After execution, enter your assessment or leave the result unverified. You can ask Claude for one revision using the original task, draft, inputs, execution status and your assessment. The runner then asks whether to search Bond again. Declining removes Bond tools for this revision. Claude must change the graph and get fresh approval before the second run.

Local JSON records in `outputs/valency/` include draft tool calls, the proposed graph, input values, literature queries and returned excerpts, execution summary and operator assessment. The optional second attempt is stored under `revision` in the same file. Arrays are summarized. Keep the original acquisitions in the instrument's normal storage.
