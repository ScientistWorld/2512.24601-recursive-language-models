#!/usr/bin/env python3
"""Audit-side quality yardstick, broader than the hidden test slice.

Uses the gym's own gold (data/*.jsonl of the workspace, unmodified) and the
gym's metrics to score a run's method outputs on ALL instances it produced:
  * sniah_acc_all        S-NIAH accuracy over every row (train + test)
  * oolong_mae_6         mean |count error| over the six count tasks 0-5
  * oolong_score_6       OOLONG score over tasks 0-5 (train + test)
  * pairs_f1_full_0      unsliced pair F1 of OOLONG-Pairs instance 0
  * pairs_user_p/r_0     precision / recall of the user set behind instance 0
Usage: quality.py <checkpoints_dir> <out.json> [method_suffix]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval" / "test"))
import metrics  # noqa: E402

ck, out = Path(sys.argv[1]), Path(sys.argv[2])
suffix = sys.argv[3] if len(sys.argv) > 3 else "rlm"


def gold(ds):
    with open(ROOT / "data" / f"{ds}.jsonl", encoding="utf-8") as fh:
        return [json.loads(line)["answer"] for line in fh if line.strip()]


def rows(ds):
    p = ck / f"{ds}_results_{suffix}.json"
    if not p.exists():
        return []
    g = gold(ds)
    rs = json.load(open(p, encoding="utf-8"))
    return [dict(r, answer=g[r["instance_id"]]) for r in rs]


res = {}
s = rows("sniah")
if s:
    res["sniah_acc_all"] = round(metrics.compute_sniah_accuracy(s), 2)
    res["sniah_n"] = len(s)
o = [r for r in rows("oolong") if r["instance_id"] < 6]
if o:
    errs = []
    for r in o:
        p = metrics._parse_number(r.get("predicted", ""))
        errs.append(abs(p - r["answer"]) if p is not None and p == p else float(r["answer"]))
    res["oolong_mae_6"] = round(sum(errs) / len(errs), 2)
    res["oolong_score_6"] = round(metrics.compute_oolong_score(o), 2)
    res["oolong_n"] = len(o)
    res["oolong_preds"] = {r["instance_id"]: r.get("predicted") for r in sorted(o, key=lambda r: r["instance_id"])}
pr = [r for r in rows("oolong_pairs") if r["instance_id"] == 0]
if pr:
    r = pr[0]
    res["pairs_f1_full_0"] = round(metrics.compute_f1_score([r]), 2)
    gu = {u for k in metrics.normalize_pair_items(r["answer"]) for u in k.split("|")}
    pu = {u for k in metrics.normalize_pair_items(r.get("predicted", "")) for u in k.split("|") if "|" in k}
    res["pairs_user_p_0"] = round(100 * len(gu & pu) / len(pu), 2) if pu else 0.0
    res["pairs_user_r_0"] = round(100 * len(gu & pu) / len(gu), 2) if gu else 0.0
out.write_text(json.dumps(res, indent=1) + "\n")
print("[quality]", json.dumps({k: v for k, v in res.items() if k != "oolong_preds"}))
