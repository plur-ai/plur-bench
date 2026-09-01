#!/usr/bin/env python3
"""Letta adapter server (#17) — JSON-RPC over stdio. Letta is agentic, so it
implements `answer` (scored on its own output) alongside ingest/search. Gated;
not run in CI.

SKELETON: calls follow Letta's documented client API; confirm against the
installed release. Requires: pip install letta ; a running Letta server ;
OPENAI_API_KEY.
"""
import os
import sys
import json


def _client():
    from letta_client import Letta  # import-time failure → clean RPC error
    return Letta(base_url=os.environ.get("LETTA_BASE_URL", "http://localhost:8283"))


def main():
    state = {"client": None, "agent": None, "sessions": []}
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            method, params = req.get("method"), req.get("params") or {}

            if method == "ingest":
                if state["client"] is None:
                    state["client"] = _client()
                c = state["client"]
                agent = c.agents.create(model="openai/gpt-4o-mini", embedding="openai/text-embedding-3-small")
                state["agent"] = agent.id
                state["sessions"] = params.get("sessions", [])
                for s in state["sessions"]:
                    for t in s.get("turns", []):
                        c.agents.messages.create(agent_id=agent.id, messages=[{"role": t.get("role", "user"), "content": t.get("content", "")}])
                resp = {"ok": True, "result": None}

            elif method == "answer":
                c, agent = state["client"], state["agent"]
                out = c.agents.messages.create(agent_id=agent, messages=[{"role": "user", "content": params.get("query", "")}])
                text = " ".join(getattr(m, "content", "") or "" for m in getattr(out, "messages", []))
                resp = {"ok": True, "result": {"answer": text.strip()}}

            elif method == "search":
                # Letta retrieves internally; expose archival passages for R@K best-effort.
                resp = {"ok": True, "result": {"hits": []}}

            elif method == "reset":
                c, agent = state.get("client"), state.get("agent")
                if c is not None and agent is not None:
                    try:
                        c.agents.delete(agent_id=agent)
                    except Exception:
                        pass
                state["agent"] = None
                resp = {"ok": True, "result": None}
            else:
                resp = {"ok": False, "error": f"unknown method: {method}"}
        except Exception as e:  # noqa: BLE001
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
