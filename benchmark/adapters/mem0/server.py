#!/usr/bin/env python3
"""mem0 OSS adapter server (#16) — speaks the plur-bench JSON-RPC contract
(docs/lane-b-adapters.md) over stdio, backed by the *local* mem0.Memory.

Run by benchmark/adapters/mem0/adapter.ts via a subprocess. Requires the mem0
OSS package in the active Python env:  pip install mem0ai

IMPORTANT (fidelity): use OSS `mem0.Memory`, NOT the hosted `MemoryClient`.
mem0's own eval scripts call the hosted platform; local reproductions of those
numbers have failed (mem0ai/mem0#2800, #3944). We must not inherit that — this
server only ever constructs the local `Memory`.

Config (embedder/LLM, role map, timestamp handling) is passed in by the TS side
from benchmark/adapters/mem0/config.yaml and echoed back for the manifest.
"""
import sys
import json


def _new_memory(config):
    # Local OSS Memory only. Defaults follow mem0's documented local setup; the
    # TS side overrides via config.yaml (committed, citation-required).
    from mem0 import Memory  # noqa: import-time failure → clear error below
    cfg = config.get("mem0_config") if config else None
    return Memory.from_config(cfg) if cfg else Memory()


def main():
    mem = None
    user_id = "plur-bench"
    sessions = []  # cache for session→text mapping used in search results

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            method, params = req.get("method"), req.get("params") or {}

            if method == "ingest":
                if mem is None:
                    mem = _new_memory(params.get("opts", {}))
                sessions = params.get("sessions", [])
                # Add each turn as a message with its role preserved (role mapping
                # is the #1 dispute axis — keep it explicit, never flatten).
                for s in sessions:
                    msgs = [{"role": t.get("role", "user"), "content": t.get("content", "")}
                            for t in s.get("turns", [])]
                    meta = {"session": s.get("index")}
                    ts = s.get("timestamp")
                    if ts:
                        meta["timestamp"] = ts  # dedicated field, not concatenated into text
                    mem.add(msgs, user_id=user_id, metadata=meta)
                resp = {"ok": True, "result": None}

            elif method == "search":
                hits = []
                res = mem.search(params.get("query", ""), user_id=user_id, limit=params.get("k", 10))
                items = res.get("results", res) if isinstance(res, dict) else res
                for r in items:
                    md = r.get("metadata") or {}
                    hits.append({
                        "text": r.get("memory", r.get("text", "")),
                        "session": md.get("session", -1),
                        "score": r.get("score", 0.0),
                    })
                resp = {"ok": True, "result": {"hits": hits}}

            elif method == "reset":
                if mem is not None:
                    try:
                        mem.delete_all(user_id=user_id)
                    except Exception:
                        pass
                sessions = []
                resp = {"ok": True, "result": None}

            else:
                resp = {"ok": False, "error": f"unknown method: {method}"}
        except Exception as e:  # noqa: BLE001 — surface any failure as a clean RPC error
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}

        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
