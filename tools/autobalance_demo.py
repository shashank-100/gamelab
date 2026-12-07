"""Auto-balance demo data: start from a lopsided 1v1, change one number at a time, re-simulate, stop when it's fair.

Every point on the chart is a real batch of simulator fights (no model yet: this is the reference solver the RL
reward is built on). Writes docs/demo/autobalance.json for docs/demo/autobalance.html.

    uv run python tools/autobalance_demo.py
"""
import collections
import copy
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gamelab import bench, engines  # noqa: E402

SEEDS = 20
OUT = ROOT / "docs" / "demo" / "autobalance.json"


def stats(game):
    spec = engines.validate(game).spec
    runs = [engines.run(spec, i, policy=bench.POLICIES["auto"]) for i in range(SEEDS)]
    out = collections.Counter(r.outcome for r in runs)
    return out["red"] / SEEDS, sum(r.time for r in runs) / SEEDS


def balance(game, who_idx, field, lo, hi, start, steps=10):
    """Bisection on one field until red wins 40-60% of fights. Returns every step, including the start."""
    g = copy.deepcopy(game)
    name = g["characters"][who_idx]["name"]
    g["characters"][who_idx][field] = start
    trail = []
    v = start
    for i in range(steps):
        rate, t = stats(g)
        trail.append({"step": i, "edit": f"set characters[{name}].{field} = {round(v, 2)}", "value": round(v, 2),
                      "red_win": round(rate, 2), "avg_seconds": round(t, 1)})
        print(json.dumps(trail[-1]), flush=True)
        if 0.4 <= rate <= 0.6:
            break
        if rate > 0.6:   # red (this fighter) too strong: lower the field
            hi = v
        else:
            lo = v
        v = round((lo + hi) / 2, 2)
        g["characters"][who_idx][field] = v
    return trail, g


def main():
    base = yaml.safe_load(open(ROOT / "games" / "pro_bending.yaml"))
    red, blue = base["characters"][0]["name"], base["characters"][1]["name"]
    trail, _ = balance(base, 0, "weight", lo=0.4, hi=6.0, start=5.0)
    data = {"game": "pro_bending", "red": red, "blue": blue, "seeds": SEEDS, "field": "weight",
            "target": [0.4, 0.6], "trail": trail}
    OUT.write_text(json.dumps(data, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
