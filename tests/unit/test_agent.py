import json
import sys
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest

from memoria.agent.llm import OpenAICompatibleLLM, ScriptedLLM
from memoria.agent.loop import CodingAgent, mcp_tool_schema
from memoria.agent.workspace import Workspace, WorkspaceError


@pytest.fixture()
def workspace(tmp_path: Path) -> Workspace:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("x = 1\n")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "a.pyc").write_text("")
    return Workspace(tmp_path)


def test_workspace_file_tools(workspace: Workspace) -> None:
    assert workspace.list_files() == "pkg/a.py"
    assert workspace.read_file("pkg/a.py") == "x = 1\n"
    workspace.write_file("pkg/new/b.py", "y = 2\n")
    assert workspace.read_file("pkg/new/b.py") == "y = 2\n"


@pytest.mark.parametrize("path", ["../outside.txt", "/etc/passwd", "pkg/../../x"])
def test_workspace_rejects_paths_outside_root(workspace: Workspace, path: str) -> None:
    with pytest.raises(WorkspaceError, match="outside the workspace"):
        workspace.write_file(path, "nope")


def test_workspace_missing_file(workspace: Workspace) -> None:
    with pytest.raises(WorkspaceError, match="No such file"):
        workspace.read_file("missing.py")


def test_run_tests_reports_exit_code(tmp_path: Path) -> None:
    ws = Workspace(tmp_path, test_command=[sys.executable, "-c", "print('ok'); raise SystemExit(3)"])
    assert ws.run_tests() == "Exit code 3\nok"


def test_tool_schemas_match_tool_names() -> None:
    assert [t["function"]["name"] for t in Workspace.tool_schemas()] == list(Workspace.TOOL_NAMES)


def test_mcp_tool_schema() -> None:
    tool = SimpleNamespace(name="recall", description="Recall.", input_schema={"type": "object", "properties": {}})
    assert mcp_tool_schema(tool) == {
        "type": "function",
        "function": {"name": "recall", "description": "Recall.", "parameters": tool.input_schema},
    }


def test_agent_without_memory_runs_tools_and_reports_errors(workspace: Workspace) -> None:
    llm = ScriptedLLM([
        [("read_file", {"path": "pkg/a.py"}), ("read_file", {"path": "../x"})],
        [("recall", {"query": "q"}), ("write_file", {"path": "b.py"})],
        "finished",
    ])
    result = anyio.run(CodingAgent(llm, workspace).run, "task")
    assert result.finished and result.final_message == "finished" and result.steps == 3
    assert [(e.name, e.is_error) for e in result.events] == [
        ("read_file", False), ("read_file", True), ("recall", True), ("write_file", True)
    ]
    assert result.events[2].output == "Error: unknown tool recall"


def test_agent_stops_at_step_limit(workspace: Workspace) -> None:
    llm = ScriptedLLM([[("list_files", {})]] * 5)
    result = anyio.run(CodingAgent(llm, workspace, max_steps=3).run, "task")
    assert not result.finished and result.steps == 3 and result.final_message is None


class FakeCompletions:
    def __init__(self, message: SimpleNamespace):
        self.message = message
        self.kwargs: dict = {}

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            choices=[SimpleNamespace(message=self.message)],
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=4),
        )


def fake_client(message: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(message)))


def tool_call(arguments: str) -> SimpleNamespace:
    return SimpleNamespace(id="c1", function=SimpleNamespace(name="read_file", arguments=arguments))


def test_openai_compatible_parses_tool_calls() -> None:
    client = fake_client(SimpleNamespace(content=None, tool_calls=[tool_call(json.dumps({"path": "a.py"}))]))
    llm = OpenAICompatibleLLM("some-model", client=client)
    turn = llm.complete([{"role": "user", "content": "hi"}], Workspace.tool_schemas())
    assert [(c.id, c.name, c.arguments) for c in turn.tool_calls] == [("c1", "read_file", {"path": "a.py"})]
    assert (turn.prompt_tokens, turn.completion_tokens) == (11, 4)
    sent = client.chat.completions.kwargs
    assert sent["model"] == "some-model" and sent["temperature"] == 0 and len(sent["tools"]) == 4


def test_openai_compatible_keeps_invalid_arguments() -> None:
    client = fake_client(SimpleNamespace(content=None, tool_calls=[tool_call("{not json")]))
    turn = OpenAICompatibleLLM("m", client=client).complete([], [])
    assert turn.tool_calls[0].arguments == {"_invalid_json": "{not json"}
    assert client.chat.completions.kwargs["tools"] is None


def test_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with pytest.raises(ValueError, match="LLM_MODEL"):
        OpenAICompatibleLLM.from_env()
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:3b")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    llm = OpenAICompatibleLLM.from_env()
    assert llm.model == "qwen2.5:3b"
    assert str(llm._client.base_url) == "http://localhost:11434/v1/"
