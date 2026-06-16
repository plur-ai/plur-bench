#!/usr/bin/env python3
"""Memobase adapter server (#17) — JSON-RPC over stdio. Gated; not run in CI.

SKELETON: follows Memobase's documented client API; confirm against the installed
release. Requires: pip install memobase ; a running Memobase server.
"""
import os
import sys
import json


def _client():
    from memobase import MemoBaseClient  # import-time failure → clean error
    return MemoBaseClient(project_url=os.environ.get("MEMOBASE_URL", "http://localhost:8019"),
                          api_key=os.environ.get("MEMOBASE_API_KEY", "secret"))


def main():
    state = {"client": None, "uid": None, "sessions": []}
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
                state["uid"] = state["client"].add_user()
                u = state["client"].get_user(state["uid"])
                state["sessions"] = params.get("sessions", [])
                for s in state["sessions"]:
                    msgs = [{"role": t.get("role", "user"), "content": t.get("content", "")} for t in s.get("turns", [])]
                    from memobase import ChatBlob
                    u.insert(ChatBlob(messages=msgs, created_at=s.get("timestamp")))
                u.flush()
                resp = {"ok": True, "result": None}
            elif method == "search":
                u = state["client"].get_user(state["uid"])
                ctx = u.context(max_token_size=2000, chats=[{"role": "user", "content": params.get("query", "")}])
                resp = {"ok": True, "result": {"hits": [{"text": ctx, "session": -1, "score": 1.0}]}}
            elif method == "reset":
                if state["client"] is not None and state["uid"] is not None:
                    try:
                        state["client"].delete_user(state["uid"])
                    except Exception:
                        pass
                state["uid"] = None
                resp = {"ok": True, "result": None}
            else:
                resp = {"ok": False, "error": f"unknown method: {method}"}
        except Exception as e:  # noqa: BLE001
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
