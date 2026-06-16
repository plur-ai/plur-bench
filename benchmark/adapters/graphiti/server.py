#!/usr/bin/env python3
"""Graphiti adapter server (#17) — JSON-RPC over stdio (docs/lane-b-adapters.md),
backed by graphiti-core + Neo4j. Gated; not run in CI.

SKELETON: the graphiti API calls below follow the documented getzep/graphiti
interface; confirm against the installed release before the first real run.
Requires: pip install graphiti-core ; a running Neo4j ; OPENAI_API_KEY.
"""
import os
import sys
import json
import asyncio


def _client():
    from graphiti_core import Graphiti  # import-time failure → clean RPC error
    return Graphiti(
        os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
        os.environ.get("NEO4J_USER", "neo4j"),
        os.environ.get("NEO4J_PASSWORD", "plur-bench"),
    )


async def handle(state, method, params):
    if method == "ingest":
        if state.get("g") is None:
            state["g"] = _client()
            await state["g"].build_indices_and_constraints()
        g = state["g"]
        for s in params.get("sessions", []):
            body = "\n".join(f"{t.get('role','user')}: {t.get('content','')}" for t in s.get("turns", []))
            await g.add_episode(
                name=f"session-{s.get('index')}",
                episode_body=body,
                source_description=f"session {s.get('index')}",
                reference_time=s.get("timestamp"),  # temporal KG field, not text
                group_id=str(s.get("index")),
            )
        return None
    if method == "search":
        g = state["g"]
        results = await g.search(params.get("query", ""), num_results=params.get("k", 10))
        hits = []
        for r in results:
            grp = getattr(r, "group_id", None)
            hits.append({"text": getattr(r, "fact", str(r)), "session": int(grp) if grp and str(grp).isdigit() else -1, "score": getattr(r, "score", 0.0)})
        return {"hits": hits}
    if method == "reset":
        g = state.get("g")
        if g is not None:
            try:
                await g.driver.execute_query("MATCH (n) DETACH DELETE n")
            except Exception:
                pass
        return None
    raise ValueError(f"unknown method: {method}")


def main():
    state = {}
    loop = asyncio.new_event_loop()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            result = loop.run_until_complete(handle(state, req.get("method"), req.get("params") or {}))
            resp = {"ok": True, "result": result}
        except Exception as e:  # noqa: BLE001
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
