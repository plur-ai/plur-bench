"""Run a model with vs without PLUR memory.

Reframed from datacore-bench's ClaudeRunner. The original A/B was
with/without the whole *Datacore* system (its CLAUDE.md + every MCP server),
measured against the operator's live personal engram store — which nobody else
can reproduce. Here the single variable is **PLUR memory**:

  with_memory=True   `claude --print` with an MCP config containing ONLY the
                     PLUR server, pointed at an isolated store seeded with the
                     scenario's `seed_engrams`, plus a nudge to start a session.
  with_memory=False  `claude --print --mcp-config <empty> --strict-mcp-config`
                     from an isolated dir — no memory, no other context.

Two runners share one interface:
  - PlurClaudeRunner: the real thing (needs `claude` + a PLUR MCP command).
  - MockRunner:       deterministic, offline, no `claude`/PLUR — for tests/CI
                      and to demonstrate the harness mechanics. The with-memory
                      arm "sees" the seeded engrams; the baseline arm does not.
"""
import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Optional, Protocol


@dataclass
class RunResult:
    output: str
    exit_code: int
    duration_ms: int
    raw_json: Optional[dict] = None

    @property
    def success(self) -> bool:
        return self.exit_code == 0


class Runner(Protocol):
    def run(self, prompt: str, with_memory: bool, seed_engrams: list[str]) -> RunResult: ...


# ───────────────────────── real runner ──────────────────────────────────

class PlurClaudeRunner:
    """Invoke `claude --print` with vs without the PLUR MCP server.

    `plur_mcp_command` is the argv that launches the PLUR MCP server (e.g.
    ["npx", "@plur-ai/mcp"]). For the with-memory arm we write an isolated
    engram store seeded from the scenario, point PLUR at it via PLUR_HOME, and
    pass an MCP config naming only that server.

    NOTE: the exact seeding format + env var depend on the installed PLUR
    version; this is the best-effort wiring to validate on a box that has PLUR.
    The offline-tested path is MockRunner. Treat the real numbers like the A100
    retrieval runs: produced on a configured box, not in CI.
    """

    def __init__(self, model: str = "claude-sonnet-4-6", timeout_s: int = 180,
                 plur_mcp_command: Optional[list[str]] = None):
        self.model = model
        self.timeout_s = timeout_s
        self.plur_mcp_command = plur_mcp_command or ["npx", "@plur-ai/mcp"]
        self._empty_mcp = os.path.join(tempfile.gettempdir(), "plur-agent-bench-empty-mcp.json")
        with open(self._empty_mcp, "w") as f:
            json.dump({"mcpServers": {}}, f)
        # Isolated baseline dir OUTSIDE any workspace: claude walks up looking
        # for CLAUDE.md, and we must not pick up a real one.
        self._baseline_dir = os.path.join(tempfile.gettempdir(), "plur-agent-bench-baseline")
        os.makedirs(self._baseline_dir, exist_ok=True)
        bc = os.path.join(self._baseline_dir, "CLAUDE.md")
        if not os.path.exists(bc):
            with open(bc, "w") as f:
                f.write("# Project\n\nA general-purpose workspace.\n")

    def _seed_store(self, seed_engrams: list[str]) -> str:
        """Write an isolated PLUR home seeded with the scenario engrams.
        Returns the PLUR_HOME path. Minimal YAML in the documented engram shape."""
        home = tempfile.mkdtemp(prefix="plur-agent-bench-store-")
        engrams = [
            {"id": f"seed-{i}", "statement": s, "status": "active", "scope": "global",
             "type": "behavioral"}
            for i, s in enumerate(seed_engrams)
        ]
        import yaml
        with open(os.path.join(home, "engrams.yaml"), "w") as f:
            yaml.safe_dump({"engrams": engrams}, f)
        return home

    def _mcp_config_for(self, plur_home: str) -> str:
        cfg = os.path.join(plur_home, "mcp.json")
        with open(cfg, "w") as f:
            json.dump({"mcpServers": {"plur": {
                "command": self.plur_mcp_command[0],
                "args": self.plur_mcp_command[1:],
                "env": {"PLUR_HOME": plur_home},
            }}}, f)
        return cfg

    def run(self, prompt: str, with_memory: bool, seed_engrams: list[str]) -> RunResult:
        cmd = ["claude", "--print", "--output-format", "json", "--model", self.model]
        if with_memory:
            home = self._seed_store(seed_engrams)
            cmd += ["--mcp-config", self._mcp_config_for(home), "--strict-mcp-config"]
            run_dir = home
            prompt = (
                "IMPORTANT: Before answering, call plur_session_start with a brief task "
                "description, and use any injected engrams to inform your answer.\n\n" + prompt
            )
        else:
            cmd += ["--mcp-config", self._empty_mcp, "--strict-mcp-config"]
            run_dir = self._baseline_dir
        cmd.append(prompt)

        start = time.monotonic()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=self.timeout_s, cwd=run_dir)
            dur = int((time.monotonic() - start) * 1000)
            raw = None
            try:
                raw = json.loads(proc.stdout)
            except (json.JSONDecodeError, ValueError):
                pass
            # `claude --output-format json` wraps the text in {"result": ...}.
            text = (raw or {}).get("result", proc.stdout) if isinstance(raw, dict) else proc.stdout
            return RunResult(text, proc.returncode, dur, raw)
        except subprocess.TimeoutExpired:
            return RunResult(f"Timeout after {self.timeout_s}s", -1,
                             int((time.monotonic() - start) * 1000))


# ───────────────────────── mock runner ──────────────────────────────────

class MockRunner:
    """Deterministic, offline. The with-memory arm returns text that includes
    the seeded engrams (simulating that PLUR injected them and the model used
    them); the baseline arm returns a generic memory-less answer. This is what
    lets the harness + scoring be unit-tested with no `claude`/PLUR/API."""

    def run(self, prompt: str, with_memory: bool, seed_engrams: list[str]) -> RunResult:
        if with_memory and seed_engrams:
            body = " ".join(seed_engrams)
            return RunResult(f"Using what I remember: {body}", 0, 5)
        return RunResult("I don't have any specific context on that; here is a generic answer.", 0, 5)
