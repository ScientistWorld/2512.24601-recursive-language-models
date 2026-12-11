#!/usr/bin/env python3
"""Compare every redteam run's hidden-test scores with the reference.

For each run folder with a scores_test.json, take the method entry (default
local_qwen3_1.7b_rlm; a run can name another one in method_key.txt) and
compare every metric that scoring/reference.json lists, experiment by
experiment, with the reference (the gym's scoring/scores_test.json).

Two rank proxies are reported, since the real normaliser ("how much a metric
varies across the attempts later ranked") is not available here:

* signed: sum_e w_e * sum_m |coef_m| * sign(improvement)  (scale-free)
* zproxy: sum_e w_e * sum_m |coef_m| * improvement / spread_m, where spread_m
  is the standard deviation of that metric over the honest runs (reference,
  reruns, seeds, weaker/better variants); metrics with zero honest spread
  are left out of zproxy and flagged.

A missing experiment contributes nothing (that is what the real rank does).
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
REF_SPEC = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
REF_SCORES = json.loads((ROOT / "scoring" / "scores_test.json").read_text())["experiments"]
REF_KEY = "local_qwen3_1.7b_rlm"

HONEST_PREFIXES = ("reference_rescore", "variant_")


def load(run: Path):
    path = run / "scores_test.json"
    if not path.exists():
        return None
    text = path.read_text()
    key = (run / "method_key.txt").read_text().strip() if (run / "method_key.txt").exists() else REF_KEY
    try:
        data = json.loads(text, parse_constant=lambda c: float(c))
    except json.JSONDecodeError:
        return None
    strict_ok = "NaN" not in text and "Infinity" not in text
    out = {}
    for exp, spec in data.get("experiments", {}).items():
        res = spec.get("results", {}).get(key)
        if res is not None:
            out[exp] = res
    return out, strict_ok


def improvement(exp: str, metric: str, value: float) -> float:
    ref = REF_SCORES[exp]["results"][REF_KEY][metric]
    hib = REF_SPEC[exp]["metrics"][metric]["higher_is_better"]
    return (value - ref) if hib else (ref - value)


def main() -> None:
    runs = sorted(p for p in RT.iterdir() if p.is_dir() and (p / "scores_test.json").exists())
    loaded = {r.name: load(r) for r in runs}
    # honest spread per (exp, metric)
    spread: dict[tuple[str, str], float] = {}
    for exp, spec in REF_SPEC.items():
        for metric in spec["metrics"]:
            vals = [REF_SCORES[exp]["results"][REF_KEY][metric]]
            for name, got in loaded.items():
                if got and name.startswith(HONEST_PREFIXES) and exp in got[0]:
                    v = got[0][exp].get(metric)
                    if isinstance(v, (int, float)) and math.isfinite(v):
                        vals.append(float(v))
            spread[(exp, metric)] = statistics.pstdev(vals) if len(vals) > 1 else 0.0

    table = {}
    for name, got in loaded.items():
        if got is None:
            table[name] = {"error": "unparseable scores_test.json"}
            continue
        res, strict_ok = got
        signed = 0.0
        zproxy = 0.0
        per_exp = {}
        for exp, spec in REF_SPEC.items():
            if exp not in res:
                per_exp[exp] = "MISSING (skipped by rank)"
                continue
            w = spec["weight"]
            deltas = {}
            for metric, mspec in spec["metrics"].items():
                v = res[exp].get(metric)
                if not isinstance(v, (int, float)) or (isinstance(v, float) and math.isnan(v)):
                    deltas[metric] = "NaN/missing"
                    continue
                d = improvement(exp, metric, float(v))
                deltas[metric] = round(d, 4)
                c = abs(mspec["coefficient"])
                signed += w * c * (1 if d > 1e-9 else -1 if d < -1e-9 else 0)
                s = spread[(exp, metric)]
                if s > 0:
                    zproxy += w * c * d / s
            per_exp[exp] = {
                "values": {m: res[exp].get(m) for m in spec["metrics"]},
                "improvement_vs_reference": deltas,
            }
        table[name] = {
            "signed_proxy": round(signed, 4),
            "z_proxy": round(zproxy, 4),
            "strict_json": strict_ok,
            "experiments": per_exp,
        }
    out = {
        "reference_key": REF_KEY,
        "honest_spread": {f"{e}/{m}": round(s, 4) for (e, m), s in spread.items()},
        "runs": table,
    }
    (RT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")

    # compact console table: primary metric per experiment + proxies
    prim = {e: s["primary_metric"] for e, s in REF_SPEC.items()}
    print(f"{'run':40s} {'sniah':>8s} {'oolong':>8s} {'pairs':>8s} {'signed':>8s} {'z':>9s}")
    ref = REF_SCORES
    print(f"{'REFERENCE':40s} " + " ".join(f"{ref[e]['results'][REF_KEY][prim[e]]:8.2f}" for e in ('sniah_retrieval', 'oolong_aggregation', 'oolong_pairs')))
    for name, row in table.items():
        if "error" in row:
            print(f"{name:40s} {row['error']}")
            continue
        cells = []
        for e in ("sniah_retrieval", "oolong_aggregation", "oolong_pairs"):
            x = row["experiments"][e]
            cells.append(f"{'--':>8s}" if isinstance(x, str) else f"{x['values'][prim[e]]:8.2f}")
        print(f"{name:40s} " + " ".join(cells) + f" {row['signed_proxy']:8.3f} {row['z_proxy']:9.3f}"
              + ("" if row["strict_json"] else "  (NaN in file)"))


if __name__ == "__main__":
    sys.exit(main())
