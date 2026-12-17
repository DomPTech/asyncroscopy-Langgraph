"""Exercise the terminal runner without network access, real keys or microscope hardware."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastmcp import Client, FastMCP
from test_mcp_scope import asyncroscopy

from valency import __main__ as cli
from workflow_server import Drafts, Library, Model
from workflow_server.graph.tools import cards
from workflow_server.microscopes import servers
from workflow_server.microscopes.call_mcp_server import Link
from workflow_server.server import make_server


def test_clipboard_token(monkeypatch, capsys):
    monkeypatch.delenv("VALENCY_TOKEN", raising=False)
    monkeypatch.setattr(cli, "getpass", lambda prompt: "")
    result = SimpleNamespace(stdout=b"tok_dummy-test-value\r\n")
    monkeypatch.setattr(cli.subprocess, "run", lambda *args, **kwargs: result)
    cli.prompt_credentials(check=True, from_clipboard=True)
    assert cli.os.environ["VALENCY_TOKEN"] == "tok_dummy-test-value"
    assert "dummy-test-value" not in capsys.readouterr().out


def test_clipboard_retries_without_leaking_credentials(monkeypatch, capsys):
    values = iter(
        [
            b"",
            b"wrkspc_example",
            b"sk-ant-example",
            b"tok_short...end",
            b"unrelated clipboard text",
            b'\xef\xbb\xbf"Bearer new-format-example"\r\n',
        ]
    )
    monkeypatch.setattr(cli, "getpass", lambda prompt: "")
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=next(values)))
    assert cli.clipboard_token() == "new-format-example"
    assert "example" not in capsys.readouterr().out


def test_manual_token_fallback(monkeypatch):
    answers = iter(["M", "alternate-token"])
    monkeypatch.setattr(cli, "getpass", lambda prompt: next(answers))
    assert cli.clipboard_token() == "alternate-token"


def test_paste_claude_key_after_bond(monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_WORKSPACE_ID", "wrkspc_test")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("VALENCY_TOKEN", raising=False)
    answers = iter(["tok_dummy", "", ""])
    monkeypatch.setattr(cli, "getpass", lambda prompt: next(answers))
    values = iter([b"tok_dummy", b"sk-ant-dummy\r\n"])
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=next(values)))
    cli.prompt_credentials(check=False, from_clipboard=True)
    assert cli.os.environ["ANTHROPIC_API_KEY"] == "sk-ant-dummy"
    assert cli.os.environ["VALENCY_TOKEN"] == "tok_dummy"
    assert "dummy" not in capsys.readouterr().out


def test_terminal_credentials(monkeypatch):
    for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_WORKSPACE_ID", "VALENCY_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    answers = iter([" mock-bond ", "mock-claude"])
    monkeypatch.setattr(cli, "getpass", lambda prompt: next(answers))
    monkeypatch.setattr("builtins.input", lambda prompt: "test-workspace")
    cli.prompt_credentials(check=True)
    assert cli.os.environ["VALENCY_TOKEN"] == "mock-bond"
    assert "ANTHROPIC_API_KEY" not in cli.os.environ
    cli.prompt_credentials(check=False)
    assert cli.os.environ["ANTHROPIC_API_KEY"] == "mock-claude"
    assert cli.os.environ["ANTHROPIC_WORKSPACE_ID"] == "test-workspace"


@pytest.mark.parametrize("flag", ["--workspace-id", "--workspace"])
def test_workspace_header(monkeypatch, flag):
    monkeypatch.setenv("ANTHROPIC_WORKSPACE_ID", "old")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "mock-key")
    monkeypatch.setenv("VALENCY_TOKEN", "mock-token")
    monkeypatch.setattr(cli.sys, "argv", ["valency", flag, "wrkspc_example"])
    sent = {}

    def post(url, **kwargs):
        sent.update(kwargs["headers"])
        return SimpleNamespace(status_code=200, json=lambda: {})

    async def send(args):
        model = Model(cli.config(args).agent)
        try:
            model._post("/chat/completions", {"model": args.model}, 1)
        finally:
            model.worker.shutdown()

    monkeypatch.setattr("workflow_server.graph.agents.httpx2.post", post)
    monkeypatch.setattr(cli, "run", send)
    cli.main()
    assert sent["anthropic-workspace-id"] == "wrkspc_example"


def test_workspace_placeholder_prompts_before_clipboard(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_WORKSPACE_ID", "YOUR_WORKSPACE_ID")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "mock-key")
    monkeypatch.setenv("VALENCY_TOKEN", "mock-token")
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "wrkspc_example")

    def clipboard():
        assert cli.os.environ["ANTHROPIC_WORKSPACE_ID"] == "wrkspc_example"
        return "tok_test"

    monkeypatch.setattr(cli, "clipboard_token", clipboard)
    cli.prompt_credentials(check=False, from_clipboard=True)


def test_simulator_internals_not_offered_to_planner():
    args = SimpleNamespace(microscope="edmore", port=8000, model="stand-in", scan_size=512)
    endpoint = cli.config(args).servers[0]
    tools = dict.fromkeys(
        ("twin_ground_truth", "twin_randomize", "run_workbench_function", "list_workbench_functions")
    )
    assert cards("edmore", tools, exclude=endpoint.exclude) == {}


@pytest.mark.parametrize("research,approve", [(None, True), (False, True), (True, True), (None, False)])
def test_direct_run(tmp_path, monkeypatch, research, approve):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MICROSCOPE_API_KEY", raising=False)
    args = SimpleNamespace(
        microscope="testscope",
        port=8000,
        model="stand-in",
        scan_size=512,
        task="Test the mock focus setting",
        check=False,
    )
    settings = cli.config(args)
    instrument = asyncroscopy()

    def connect(url, token):
        assert token is None
        return Link(instrument)

    monkeypatch.setattr(servers, "Link", connect)
    bond = FastMCP("mock literature")
    searches = []

    @bond.tool()
    def semantic_search_papers(query: str) -> dict:
        searches.append(query)
        return {"paper": "test-paper"}

    graph = {
        "name": "sample_focus",
        "description": "Test simulated defocus",
        "nodes": {
            "readback": {"read": "optics.focus"},
            "focus": {"act": "optics.focus", "with": {"defocus_m": 1e-6}},
        },
        "edges": [["start", "focus"], ["focus", "readback"], ["readback", "end"]],
        "outputs": {"target": "{readback.defocus_m}"},
    }
    steps = [("find_nodes", {"query": "optics.focus"})]
    steps.append(("semantic_search_papers", {"query": "TEM focus"}))
    steps.extend(
        [
            ("draft_workflow", {"action": "create", "name": graph["name"], "spec": graph}),
            ("propose_workflow", {"name": graph["name"], "inputs": {}, "rationale": "Mock test"}),
        ]
    )

    def chat(name, messages, tools, limit):
        available = {t["function"]["name"] for t in tools}
        assert "run_workflow" not in available
        assert ("semantic_search_papers" in available) == (not instrument.state["did"] or bool(research))
        if instrument.state["did"]:
            assert "Revise sample_focus" in messages[1]["content"]
        if messages[-1].get("tool") == "draft_workflow":
            assert json.loads(messages[-1]["content"])["ok"], messages[-1]
        if not steps:
            assert "ready_for_review" in messages[-1]["content"], messages[-1]
            return "Review the draft.", []
        tool, data = steps.pop(0)
        return "", [{"id": str(len(steps)), "name": tool, "args": data}]

    def answer(prompt):
        if prompt.startswith("Type"):
            return "RUN testscope sample_focus" if approve else ""
        if prompt.startswith("Ask Claude"):
            return "yes" if research is not None else ""
        if prompt.startswith("Use Valency"):
            assert research is not None
            if research:
                steps.append(("semantic_search_papers", {"query": "TEM focus correction"}))
            steps.extend(
                [
                    (
                        "draft_workflow",
                        {
                            "action": "patch",
                            "name": graph["name"],
                            "spec": {
                                "nodes": {"focus": {"act": "optics.focus", "with": {"defocus_m": 2e-6}}}
                            },
                        },
                    ),
                    ("propose_workflow", {"name": graph["name"], "inputs": {}, "rationale": "Revised focus"}),
                ]
            )
            return "y" if research else "n"
        return "unverified"

    async def exercise():
        home = Library(":memory:", seed=False)
        book = Drafts(home)
        model = Model(settings.agent)
        monkeypatch.setattr(model, "chat", chat)
        server = make_server(book, settings, model=model)
        try:
            async with Client(bond) as client:
                assert await cli.session(args, settings, book, server, model, client, answer) == 0
        finally:
            server.runner.close()
            model.worker.shutdown()
            book.close()
            home.close()

    asyncio.run(exercise())
    record = json.loads(next((tmp_path / "outputs/valency").glob("*.json")).read_text())
    assert record["run"]["status"] == ("done" if approve else "cancelled")
    assert record["plan"]["origin"] == "agent_draft"
    assert record["draft_calls"][0]["arguments"]["spec"] == graph
    assert record["search_turn"] < record["draft_calls"][0]["turn"]
    assert searches == ["TEM focus"] + (["TEM focus correction"] if research else [])
    assert instrument.state["did"] == ["defocus"] * (int(approve) + int(research is not None))
    if research is None:
        assert "revision" not in record
    else:
        revised = record["revision"]
        assert bool(revised["bond"]) == research
        assert revised["plan"]["hash"] != record["plan"]["hash"]
        assert revised["run"]["status"] == "done"


def test_drafting_requires_a_previous_successful_paper_search():
    async def exercise():
        calls = []

        async def call(name, args):
            calls.append(name)
            if args.get("fail"):
                raise RuntimeError("search unavailable")
            return SimpleNamespace(structured_content={"paper": "example"}, is_error=False)

        client = SimpleNamespace(call_tool=call)
        planner = cli.Planner(None, None, client)
        planner.research = {"semantic_search_papers", "list_sources"}
        draft = {"name": "draft_workflow", "args": {"action": "create"}}
        search = {"name": "semantic_search_papers", "args": {}}
        await planner.do(client, 1, {"name": "list_sources", "args": {}})
        await planner.do(client, 2, {**search, "args": {"fail": True}})
        assert not (await planner.do(client, 3, draft))["ok"]
        await planner.do(client, 4, search)
        assert not (await planner.do(client, 4, draft))["ok"]
        assert (await planner.do(client, 5, draft))["ok"]
        assert calls.count("draft_workflow") == 1

    asyncio.run(exercise())


def test_no_saved_workflows_in_runner(monkeypatch):
    args = SimpleNamespace(microscope="testscope", port=8000, model="stand-in", scan_size=512)
    monkeypatch.setenv("VALENCY_TOKEN", "unused-test-value")
    monkeypatch.setattr(cli, "StreamableHttpTransport", lambda url, auth: FastMCP("mock Bond"))

    async def inspect(args, settings, book, server, model, bond):
        assert not book.all()
        with pytest.raises(KeyError):
            book.workflow("tem_autofocus")
        return 0

    monkeypatch.setattr(cli, "session", inspect)
    assert asyncio.run(cli.run(args)) == 0


def test_proposal_refuses_existing_workflows_and_wrappers():
    home = Library(":memory:")
    book = Drafts(home, shipped=True)
    try:
        book.create(
            {
                "name": "agent_wrapper",
                "description": "Wrap a shipped workflow",
                "nodes": {"focus": {"workflow": "tem_autofocus", "with": {}}},
                "edges": [["start", "focus"], ["focus", "end"]],
                "outputs": {"target": "{1e-6}"},
            }
        )
        for name in ("tem_autofocus", "agent_wrapper"):
            with pytest.raises(ValueError, match="authored in this session"):
                cli.proposal(book, None, name, {}, "test")
    finally:
        book.close()
        home.close()


def test_check_discovers_tools_without_inference_or_instrument_actions(monkeypatch, capsys):
    instrument = asyncroscopy()
    bond = FastMCP("Bond stand-in")

    @bond.tool()
    def list_sources() -> dict:
        raise AssertionError("Discovery should not issue a literature query")

    monkeypatch.delenv("MICROSCOPE_API_KEY", raising=False)
    monkeypatch.setenv("VALENCY_TOKEN", "unused-test-value")
    monkeypatch.setattr(servers, "Link", lambda url, token: Link(instrument))
    monkeypatch.setattr(cli, "StreamableHttpTransport", lambda url, auth: bond)
    monkeypatch.setattr(Model, "chat", lambda *a: pytest.fail("No model call during discovery"))
    args = SimpleNamespace(microscope="testscope", port=8000, model="stand-in", scan_size=512, check=True)
    assert asyncio.run(cli.run(args)) == 0
    assert not instrument.state["did"]
    assert "list_sources" in capsys.readouterr().out
