#!/usr/bin/env python3
"""Supermemory adapter server (#17) — JSON-RPC over stdio. HOSTED; runs only when
SUPERMEMORY_API_KEY is set (the TS builder gates this). Not run in CI.

SKELETON: follows the supermemory client docs; confirm against the installed
release. Requires: pip install supermemory ; SUPERMEMORY_API_KEY.
"""
import os
import sys
import json


def _client():
    from supermemory import Supermemory  # import-time failure → clean error
    return Supermemory(api_key=os.environ["SUPERMEMORY_API_KEY"])


def main():
    state = {"client": None, "container": "plur-bench", "sessions": []}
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
                state["sessions"] = params.get("sessions", [])
                for s in state["sessions"]:
                    body = "\n".join(f"{t.get('role','user')}: {t.get('content','')}" for t in s.get("turns", []))
                    c.memories.add(content=body, container_tag=f"{state['container']}-{s.get('index')}")
                resp = {"ok": True, "result": None}
            elif method == "search":
                c = state["client"]
                res = c.search.execute(q=params.get("query", ""), limit=params.get("k", 10))
                hits = [{"text": getattr(r, "memory", str(r)), "session": -1, "score": getattr(r, "score", 0.0)} for r in getattr(res, "results", [])]
                resp = {"ok": True, "result": {"hits": hits}}
            elif method == "reset":
                resp = {"ok": True, "result": None}
            else:
                resp = {"ok": False, "error": f"unknown method: {method}"}
        except Exception as e:  # noqa: BLE001
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
