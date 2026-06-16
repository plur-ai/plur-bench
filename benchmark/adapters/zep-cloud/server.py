#!/usr/bin/env python3
"""Zep Cloud adapter server (#17) — JSON-RPC over stdio. HOSTED; runs only when
ZEP_API_KEY is set (the TS builder gates this). Not run in CI.

SKELETON: follows the zep-cloud client docs; confirm against the installed
release. Requires: pip install zep-cloud ; ZEP_API_KEY.
"""
import os
import sys
import json


def _client():
    from zep_cloud.client import Zep  # import-time failure → clean error
    return Zep(api_key=os.environ["ZEP_API_KEY"])


def main():
    state = {"client": None, "thread": "plur-bench", "sessions": []}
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
                    msgs = [{"role": t.get("role", "user"), "content": t.get("content", ""),
                             "created_at": s.get("timestamp")} for t in s.get("turns", [])]
                    c.thread.add_messages(thread_id=f"{state['thread']}-{s.get('index')}", messages=msgs)
                resp = {"ok": True, "result": None}
            elif method == "search":
                c = state["client"]
                res = c.graph.search(query=params.get("query", ""), limit=params.get("k", 10))
                hits = [{"text": getattr(e, "fact", str(e)), "session": -1, "score": getattr(e, "score", 0.0)} for e in getattr(res, "edges", [])]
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
