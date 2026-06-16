#!/usr/bin/env python3
"""LangMem adapter server (#17) — JSON-RPC over stdio. Gated; not run in CI.

SKELETON: follows LangMem's documented InMemoryStore + memory-manager API;
confirm against the installed release. Requires: pip install langmem langgraph ;
OPENAI_API_KEY.
"""
import sys
import json


def _store():
    from langgraph.store.memory import InMemoryStore  # import-time failure → clean error
    return InMemoryStore(index={"dims": 1536, "embed": "openai:text-embedding-3-small"})


def main():
    state = {"store": None, "sessions": []}
    NS = ("plur-bench", "memories")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            method, params = req.get("method"), req.get("params") or {}
            if method == "ingest":
                state["store"] = _store()
                state["sessions"] = params.get("sessions", [])
                for s in state["sessions"]:
                    body = "\n".join(f"{t.get('role','user')}: {t.get('content','')}" for t in s.get("turns", []))
                    state["store"].put(NS, f"s{s.get('index')}", {"text": body, "session": s.get("index")})
                resp = {"ok": True, "result": None}
            elif method == "search":
                items = state["store"].search(NS, query=params.get("query", ""), limit=params.get("k", 10))
                hits = [{"text": it.value.get("text", ""), "session": it.value.get("session", -1), "score": getattr(it, "score", 0.0) or 0.0} for it in items]
                resp = {"ok": True, "result": {"hits": hits}}
            elif method == "reset":
                state["store"] = None
                resp = {"ok": True, "result": None}
            else:
                resp = {"ok": False, "error": f"unknown method: {method}"}
        except Exception as e:  # noqa: BLE001
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
