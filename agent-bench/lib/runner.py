"""Run a model with vs without PLUR memory — three arms, with token accounting.

Reframed from datacore-bench's ClaudeRunner. The original A/B was
with/without the whole *Datacore* system (its CLAUDE.md + every MCP server),
measured against the operator's live personal engram store — which nobody else
can reproduce. Here the variable is **PLUR memory**, and there are three arms:

  "memory"        `claude --print` with an MCP config containing ONLY the PLUR
                  server, pointed at an isolated store seeded with the scenario's
                  `seed_engrams`, plus a nudge to start a session.
  "baseline"      `claude --print` with an empty MCP config from an isolated dir
                  — no memory, no other context.
  "full_context"  no PLUR, but the scenario's `full_context_source` (the raw
                  document a memoryless agent would be handed) is dumped into the
                  prompt. This is the honest baseline the token-economics result
                  measures against (DEV-2 / issue #42): memory retrieves a few
                  engrams; full_context injects the whole source.

Every RunResult now carries `usage` (input/output/context tokens) so the harness
can report the token/cost reduction of `memory` vs `full_context` (DEV-1).

Two runners share one interface:
  - PlurClaudeRunner: the real thing (needs `claude` + a PLUR MCP command).
  - MockRunner:       deterministic, offline — for tests/CI and to demonstrate
                      the mechanics, including that full_context costs more tokens
                      than memory at matched answer quality.
"""
import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Optional, Protocol

from lib.pricing import estimate_tokens

ARMS = ("memory", "baseline", "full_context")


@dataclass
class RunResult:
    output: str
    exit_code: int
    duration_ms: int
    raw_json: Optional[dict] = None
    # {input_tokens, output_tokens, context_tokens}. context_tokens is the size
    # of the knowledge supplied to this arm (injected engrams vs dumped source);
    # input_tokens is what the model actually consumed (from `usage` when real).
    usage: dict = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return self.exit_code == 0


class Runner(Protocol):
    def run(self, prompt: str, arm: str, seed_engrams: list[str],
            full_context: Optional[str] = None) -> RunResult: ...


def _full_context_text(full_context: Optional[str], seed_engrams: list[str]) -> str:
    """The source the full_context arm dumps into the window. Falls back to the
    seed engrams (a conservative source that understates the saving)."""
    if full_context:
        return full_context
    return "\n".join(seed_engrams)


# ───────────────────────── real runner ──────────────────────────────────

class PlurClaudeRunner:
    """Invoke `claude --print` for one of the three arms.

    `plur_mcp_command` is the argv that launches the PLUR MCP server (e.g.
    ["npx", "@plur-ai/mcp"]). For the memory arm we write an isolated engram
    store seeded from the scenario, point PLUR at it via PLUR_HOME, and pass an
    MCP config naming only that server.

    NOTE: the exact seeding format + env var depend on the installed PLUR
    version; this is best-effort wiring to validate on a box that has PLUR.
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

    def run(self, prompt: str, arm: str, seed_engrams: list[str],
            full_context: Optional[str] = None) -> RunResult:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
        cmd = ["claude", "--print", "--output-format", "json", "--model", self.model]
        context_tokens = 0

        if arm == "memory":
            home = self._seed_store(seed_engrams)
            cmd += ["--mcp-config", self._mcp_config_for(home), "--strict-mcp-config"]
            run_dir = home
            prompt = (
                "IMPORTANT: Before answering, call plur_session_start with a brief task "
                "description, and use any injected engrams to inform your answer.\n\n" + prompt
            )
            # Best-effort estimate of the memory injected (upper bound: all seeds).
            context_tokens = estimate_tokens("\n".join(seed_engrams))
        elif arm == "full_context":
            source = _full_context_text(full_context, seed_engrams)
            cmd += ["--mcp-config", self._empty_mcp, "--strict-mcp-config"]
            run_dir = self._baseline_dir
            prompt = (
                "Use the following reference material to answer the question.\n\n"
                f"--- reference ---\n{source}\n--- end reference ---\n\n{prompt}"
            )
            context_tokens = estimate_tokens(source)
        else:  # baseline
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
            text = (raw or {}).get("result", proc.stdout) if isinstance(raw, dict) else proc.stdout
            usage = self._extract_usage(raw, prompt, text, context_tokens)
            return RunResult(text, proc.returncode, dur, raw, usage)
        except subprocess.TimeoutExpired:
            return RunResult(f"Timeout after {self.timeout_s}s", -1,
                             int((time.monotonic() - start) * 1000),
                             usage={"input_tokens": 0, "output_tokens": 0,
                                    "context_tokens": context_tokens})

    @staticmethod
    def _extract_usage(raw, prompt: str, text: str, context_tokens: int) -> dict:
        """Prefer the model's reported usage; fall back to an estimate so a run
        never reports zero tokens on a real (but usage-less) response."""
        u = raw.get("usage") if isinstance(raw, dict) else None
        if isinstance(u, dict) and (u.get("input_tokens") or u.get("output_tokens")):
            return {
                "input_tokens": int(u.get("input_tokens", 0) or 0),
                "output_tokens": int(u.get("output_tokens", 0) or 0),
                "context_tokens": context_tokens,
            }
        return {
            "input_tokens": estimate_tokens(prompt),
            "output_tokens": estimate_tokens(text),
            "context_tokens": context_tokens,
        }


# ───────────────────────── mock runner ──────────────────────────────────

class MockRunner:
    """Deterministic, offline. The memory arm returns text that includes the
    seeded engrams (simulating that PLUR injected them and the model used them);
    the full_context arm returns text drawn from the dumped source (so it reaches
    the SAME answer quality as memory) but at a much larger input-token cost; the
    baseline arm returns a generic memory-less answer. This lets the harness,
    scoring, AND token accounting be unit-tested with no claude/PLUR/API."""

    def run(self, prompt: str, arm: str, seed_engrams: list[str],
            full_context: Optional[str] = None) -> RunResult:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")

        if arm == "memory" and seed_engrams:
            body = " ".join(seed_engrams)
            output = f"Using what I remember: {body}"
            context = "\n".join(seed_engrams)
        elif arm == "full_context":
            source = _full_context_text(full_context, seed_engrams)
            # Same information reaches the model, so quality matches memory — but
            # the whole source is in the prompt, so input tokens are far larger.
            output = f"Based on the reference material: {source}"
            context = source
        else:  # baseline, or memory with no seeds
            output = "I don't have any specific context on that; here is a generic answer."
            context = ""

        ctx_tokens = estimate_tokens(context)
        usage = {
            "input_tokens": estimate_tokens(prompt) + ctx_tokens,
            "output_tokens": estimate_tokens(output),
            "context_tokens": ctx_tokens,
        }
        return RunResult(output, 0, 5, usage=usage)
