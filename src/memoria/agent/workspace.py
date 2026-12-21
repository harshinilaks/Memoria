"""File and test tools for the example agent, confined to one directory."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

MAX_READ_CHARS = 20_000
MAX_OUTPUT_CHARS = 4_000
SKIPPED_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"}


class WorkspaceError(Exception):
    pass


class Workspace:
    def __init__(self, root: Path, test_command: list[str] | None = None, timeout: float = 120):
        self.root = Path(root).resolve()
        self.test_command = test_command or [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
        self.timeout = timeout

    def list_files(self) -> str:
        files = [
            str(path.relative_to(self.root))
            for path in sorted(self.root.rglob("*"))
            if path.is_file() and not SKIPPED_DIRS.intersection(path.relative_to(self.root).parts)
        ]
        return "\n".join(files) or "(empty)"

    def read_file(self, path: str) -> str:
        target = self._resolve(path)
        if not target.is_file():
            raise WorkspaceError(f"No such file: {path}")
        text = target.read_text(errors="replace")
        return text if len(text) <= MAX_READ_CHARS else text[:MAX_READ_CHARS] + "\n... (truncated)"

    def write_file(self, path: str, content: str) -> str:
        target = self._resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        return f"Wrote {len(content)} characters to {path}."

    def run_tests(self) -> str:
        try:
            # No bytecode cache: a file rewritten within the same second at the same size
            # would otherwise run from its stale .pyc.
            result = subprocess.run(
                self.test_command, cwd=self.root, capture_output=True, text=True, timeout=self.timeout,
                env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"},
            )
        except subprocess.TimeoutExpired:
            return f"Tests timed out after {self.timeout:.0f}s."
        output = (result.stdout + result.stderr).strip()
        return f"Exit code {result.returncode}\n{output[-MAX_OUTPUT_CHARS:]}"

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "list_files":
            return self.list_files()
        if name == "read_file":
            return self.read_file(arguments["path"])
        if name == "write_file":
            return self.write_file(arguments["path"], arguments["content"])
        if name == "run_tests":
            return self.run_tests()
        raise WorkspaceError(f"Unknown workspace tool: {name}")

    def _resolve(self, path: str) -> Path:
        target = (self.root / path).resolve()
        if not target.is_relative_to(self.root):
            raise WorkspaceError(f"Path is outside the workspace: {path}")
        return target

    TOOL_NAMES = ("list_files", "read_file", "write_file", "run_tests")

    @staticmethod
    def tool_schemas() -> list[dict[str, Any]]:
        def tool(name: str, description: str, properties: dict[str, Any] | None = None) -> dict[str, Any]:
            return {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": {
                        "type": "object",
                        "properties": properties or {},
                        "required": list(properties or {}),
                    },
                },
            }

        path = {"type": "string", "description": "Path relative to the repository root."}
        return [
            tool("list_files", "List all files in the repository."),
            tool("read_file", "Read a file.", {"path": path}),
            tool("write_file", "Create or overwrite a file with the full new content.",
                 {"path": path, "content": {"type": "string"}}),
            tool("run_tests", "Run the test suite and return the output."),
        ]
