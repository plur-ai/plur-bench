#!/usr/bin/env python3
"""
Paired significance + equivalence statistics for plur-bench retrieval arms.

The per-question harness (benchmark/per-question.ts) writes one checkpoint JSON
per question under --checkpoint-dir, each carrying {question_id, hit_1, hit_5,
hit_10, methodology_hash, ...}. Two arms measured on the same corpus are PAIRED
by question_id, so the right test is not two independent proportions — it is
McNemar on the discordant pairs, plus a TOST equivalence test when the claim is
"these are the same to within delta" (e.g. "local parity with the frontier").

This answers the paper's H1 gate: the +0.6pp the reranker adds over hybrid is
almost certainly NOT significant on N=500, and the two arms are statistically
EQUIVALENT within 2pp. That is the honest, defensible result — dense embedding
is the workhorse; the rest is at-parity, fully local.

Pure stdlib (math only). No numpy/scipy — keeps the analysis layer dependency
free so it runs anywhere the harness runs.

Usage:
    # Compare two arms (checkpoint dirs), metric defaults to hit_5:
    python3 scripts/paired_stats.py compare results/hybrid-chunk-cp results/rerank-chunk-cp
    python3 scripts/paired_stats.py compare A B --metric hit_1 --delta 0.02

    # Cross-seed mean ± SD of R@K for one arm given several seed dirs:
    python3 scripts/paired_stats.py seeds results/rerank-seed1 results/rerank-seed2 ...

    # Self-test:
    python3 scripts/test_paired_stats.py
"""
import argparse
import json
import math
import sys
from pathlib import Path

Z95 = 1.959963984540054   # two-sided 95%
Z90 = 1.6448536269514722  # one-sided 95% / TOST (90% two-sided CI)


# ───────────────────────── core statistics ──────────────────────────────

def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test (binomial on discordant pairs).

    b, c are the two discordant counts (A-hit/B-miss and A-miss/B-hit). Under
    H0 each discordant pair is a fair coin, so the smaller count is Binomial(b+c,
    0.5). Two-sided p = 2 * smaller-tail, capped at 1. n=0 → p=1 (identical)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def wilson_ci(hits: int, n: int, z: float = Z95):
    """Wilson score interval for a binomial proportion. Returns (lo, hi).
    Better than normal-approx at the high recall we live at (~0.97)."""
    if n == 0:
        return (0.0, 1.0)
    p = hits / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def tost_equivalence(n_a_only: int, n_b_only: int, n: int, delta: float = 0.02):
    """TOST equivalence on the PAIRED recall difference (B - A).

    diff = (n_b_only - n_a_only)/n. McNemar SE of the paired difference:
        SE = sqrt((b+c) - (b-c)^2/n) / n.
    Equivalent at margin ±delta when the 90% CI (the TOST CI for alpha=0.05)
    lies entirely inside (-delta, +delta)."""
    if n == 0:
        return {"diff": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0,
                "delta": delta, "equivalent": False}
    b, c = n_a_only, n_b_only
    diff = (c - b) / n
    var = ((b + c) - (b - c) ** 2 / n) / (n * n)
    se = math.sqrt(max(0.0, var))
    ci_low = diff - Z90 * se
    ci_high = diff + Z90 * se
    equivalent = (ci_low > -delta) and (ci_high < delta)
    return {"diff": diff, "se": se, "ci_low": ci_low, "ci_high": ci_high,
            "delta": delta, "equivalent": equivalent}


def contingency(arm_a: dict, arm_b: dict) -> dict:
    """2x2 paired contingency over questions present in BOTH arms.
    arm_a / arm_b map question_id -> bool (hit)."""
    shared = set(arm_a) & set(arm_b)
    n_both = n_a_only = n_b_only = n_neither = 0
    for q in shared:
        a, bb = bool(arm_a[q]), bool(arm_b[q])
        if a and bb:
            n_both += 1
        elif a and not bb:
            n_a_only += 1
        elif not a and bb:
            n_b_only += 1
        else:
            n_neither += 1
    return {"n": len(shared), "n_both": n_both, "n_a_only": n_a_only,
            "n_b_only": n_b_only, "n_neither": n_neither,
            "only_in_a": len(set(arm_a) - set(arm_b)),
            "only_in_b": len(set(arm_b) - set(arm_a))}


def paired_compare(arm_a: dict, arm_b: dict, delta: float = 0.02) -> dict:
    """Full paired comparison: contingency, recalls + Wilson CIs, McNemar p,
    and TOST equivalence verdict."""
    ct = contingency(arm_a, arm_b)
    n = ct["n"]
    hits_a = ct["n_both"] + ct["n_a_only"]
    hits_b = ct["n_both"] + ct["n_b_only"]
    return {
        **ct,
        "recall_a": hits_a / n if n else None,
        "recall_b": hits_b / n if n else None,
        "wilson_a": wilson_ci(hits_a, n),
        "wilson_b": wilson_ci(hits_b, n),
        "mcnemar_p": mcnemar_exact(ct["n_a_only"], ct["n_b_only"]),
        "tost": tost_equivalence(ct["n_a_only"], ct["n_b_only"], n, delta),
    }


# ───────────────────────── checkpoint loading ───────────────────────────

def load_arm(checkpoint_dir: Path, metric: str = "hit_5"):
    """Load {question_id: bool} for a metric from a checkpoint dir, plus an
    `info` dict describing the protocol the arm was measured under.

    Comparability for retrieval R@K hinges on granularity + session_dedup (the
    protocol must match), NOT on `mode` — mode is the independent variable we
    are comparing. corpus mismatch surfaces separately as disjoint question_ids.
    The full methodology_hash includes mode, so it deliberately differs across
    arms and is NOT used as the comparability guard."""
    arm, skipped = {}, 0
    info = {"granularities": set(), "dedups": set(), "modes": set(), "hashes": set()}
    for f in sorted(checkpoint_dir.glob("*.json")):
        try:
            r = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            skipped += 1
            continue
        qid = r.get("question_id")
        if qid is None or metric not in r:
            skipped += 1
            continue
        arm[qid] = bool(r[metric])
        if "granularity" in r:
            info["granularities"].add(r["granularity"])
        if "dedup_sessions" in r:
            info["dedups"].add(bool(r["dedup_sessions"]))
        if r.get("mode"):
            info["modes"].add(r["mode"])
        if r.get("methodology_hash"):
            info["hashes"].add(r["methodology_hash"])
    info["skipped"] = skipped
    return arm, info


def seed_recall(checkpoint_dir: Path, metric: str = "hit_5"):
    arm, _ = load_arm(checkpoint_dir, metric)
    if not arm:
        return None
    return sum(arm.values()) / len(arm)


def _mean_sd(xs):
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return m, math.sqrt(var)


# ───────────────────────── CLI ──────────────────────────────────────────

def cmd_compare(args):
    a_dir, b_dir = Path(args.arm_a), Path(args.arm_b)
    arm_a, info_a = load_arm(a_dir, args.metric)
    arm_b, info_b = load_arm(b_dir, args.metric)
    if not arm_a or not arm_b:
        print(f"error: empty arm(s) — A={len(arm_a)} B={len(arm_b)} for metric {args.metric}",
              file=sys.stderr)
        return 1

    res = paired_compare(arm_a, arm_b, delta=args.delta)
    pct = lambda x: f"{x*100:.2f}%" if x is not None else "—"
    ci = lambda t: f"[{t[0]*100:.2f}, {t[1]*100:.2f}]"
    modes = lambda s: ",".join(sorted(s)) or "?"

    print(f"Paired comparison on {args.metric}  (delta={args.delta*100:.1f}pp)")
    print(f"  A = {a_dir.name}  (mode={modes(info_a['modes'])})")
    print(f"  B = {b_dir.name}  (mode={modes(info_b['modes'])})")
    # Comparability guard: protocol (granularity + dedup) must match; mode may differ.
    if info_a["granularities"] != info_b["granularities"] or len(info_a["granularities"]) > 1:
        print(f"  ⚠ granularity MISMATCH (A={modes(info_a['granularities'])} "
              f"B={modes(info_b['granularities'])}) — protocols differ, NOT comparable.")
    if info_a["dedups"] != info_b["dedups"] or len(info_a["dedups"]) > 1:
        print(f"  ⚠ session_dedup MISMATCH (A={info_a['dedups']} B={info_b['dedups']}) — NOT comparable.")
    if res["only_in_a"] or res["only_in_b"]:
        print(f"  note: {res['only_in_a']} questions only in A, {res['only_in_b']} only in B "
              f"(excluded; {res['n']} paired).")
    print()
    print(f"  N (paired)        {res['n']}")
    print(f"  Recall A          {pct(res['recall_a'])}   95% CI {ci(res['wilson_a'])}")
    print(f"  Recall B          {pct(res['recall_b'])}   95% CI {ci(res['wilson_b'])}")
    print(f"  Difference (B-A)  {res['tost']['diff']*100:+.2f}pp")
    print()
    print(f"  Contingency       both={res['n_both']}  A-only={res['n_a_only']}  "
          f"B-only={res['n_b_only']}  neither={res['n_neither']}")
    print(f"  McNemar exact p   {res['mcnemar_p']:.4f}   "
          f"{'SIGNIFICANT' if res['mcnemar_p'] < 0.05 else 'not significant'} at 0.05")
    t = res["tost"]
    print(f"  TOST 90% CI       [{t['ci_low']*100:+.2f}, {t['ci_high']*100:+.2f}]pp  "
          f"vs margin ±{args.delta*100:.1f}pp")
    print(f"  Equivalence       {'EQUIVALENT' if t['equivalent'] else 'NOT shown'} "
          f"within ±{args.delta*100:.1f}pp")
    print()
    verdict = (
        "B significantly better" if res["mcnemar_p"] < 0.05 and res["tost"]["diff"] > 0 else
        "A significantly better" if res["mcnemar_p"] < 0.05 and res["tost"]["diff"] < 0 else
        "statistical parity (no significant difference; equivalent within margin)"
        if t["equivalent"] else
        "inconclusive (not significant, but equivalence not established — need larger N)"
    )
    print(f"  VERDICT: {verdict}")
    if args.json:
        print(json.dumps(res, indent=2))
    return 0


def cmd_seeds(args):
    recalls = []
    for d in args.dirs:
        r = seed_recall(Path(d), args.metric)
        if r is None:
            print(f"  [skip] {d}: empty", file=sys.stderr)
            continue
        recalls.append(r)
        print(f"  {Path(d).name:40s} {args.metric}={r*100:.2f}%")
    if not recalls:
        print("error: no seeds loaded", file=sys.stderr)
        return 1
    m, sd = _mean_sd(recalls)
    print()
    print(f"  seeds={len(recalls)}  mean {args.metric}={m*100:.2f}%  SD={sd*100:.2f}pp")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compare", help="paired McNemar + TOST between two arms")
    c.add_argument("arm_a"); c.add_argument("arm_b")
    c.add_argument("--metric", default="hit_5", choices=["hit_1", "hit_5", "hit_10"])
    c.add_argument("--delta", type=float, default=0.02, help="equivalence margin (default 0.02 = 2pp)")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_compare)

    s = sub.add_parser("seeds", help="cross-seed mean ± SD of R@K for one arm")
    s.add_argument("dirs", nargs="+")
    s.add_argument("--metric", default="hit_5", choices=["hit_1", "hit_5", "hit_10"])
    s.set_defaults(func=cmd_seeds)

    args = ap.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
