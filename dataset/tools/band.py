"""Top-50 drift between two pooled model runs (n_battles >= 3), §6 band metrics.

usage: band.py <run_a> <run_b>
run_a is read from DATABASE_URL; run_b from DATABASE_URL_B when set, else DATABASE_URL.
"""
import os
import statistics as st
import sys

import sqlalchemy as sa

RO = {"options": "-c default_transaction_read_only=on"}


def load(url, run):
    e = sa.create_engine(url, connect_args=RO)
    with e.connect() as c:
        rows = c.execute(sa.text(
            "select g.canonical_name, s.total_war, s.war_sd, s.rank, s.n_battles "
            "from general_skill_estimates s join generals g using(general_id) where s.run_id=:r"), {"r": run}).all()
        d = c.execute(sa.text("select diagnostics from model_runs where run_id=:r"), {"r": run}).scalar()
    bf = (d or {}).get("rubin", {}).get("beta_force")
    # keyed by name: general_ids are not stable across a refit from extract
    return {r[0]: {"war": float(r[1]), "sd": float(r[2]), "rank": int(r[3]), "n": int(r[4])} for r in rows}, bf


def top50(G):
    rows = sorted(((k, x) for k, x in G.items() if x["n"] >= 3), key=lambda t: t[1]["rank"])
    return [k for k, _ in rows[:50]]


a_run, b_run = int(sys.argv[1]), int(sys.argv[2])
A, bfa = load(os.environ["DATABASE_URL"], a_run)
B, bfb = load(os.environ.get("DATABASE_URL_B", os.environ["DATABASE_URL"]), b_run)
TA, TB = top50(A), top50(B)
both = [g for g in TA if g in TB]
d = {g: (B[g]["war"] - A[g]["war"]) / A[g]["sd"] for g in both}
ranks = {g: abs(B[g]["rank"] - A[g]["rank"]) for g in both}
print(f"runs {a_run} vs {b_run}; beta_force {bfa} vs {bfb}")
print("top50 overlap", len(both), "exits", [g for g in TA if g not in TB], "entries", [g for g in TB if g not in TA])
print("median |dWAR|/sd", round(st.median(abs(x) for x in d.values()), 4),
      "max", round(max(abs(x) for x in d.values()), 4), "up", sum(x > 0 for x in d.values()),
      "down", sum(x < 0 for x in d.values()))
print("signed mean dWAR/sd", round(st.mean(d.values()), 4))
print("max rank move", max(ranks.values()), [g for g, r in ranks.items() if r == max(ranks.values())])
print("top10 of a, max |dWAR|/sd", round(max(abs(d[g]) for g in TA[:10] if g in d), 4))
for g in sorted(both, key=lambda g: -abs(d[g]))[:5]:
    print(f"  {A[g]['rank']:>3}->{B[g]['rank']:<3} {g}: {A[g]['war']:.3f} -> {B[g]['war']:.3f} ({d[g]:+.3f} sd)")
