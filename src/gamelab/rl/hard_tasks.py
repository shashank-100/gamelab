"""Harder edit tasks for Experiment D: the easy generator (rl/tasks.py) is saturated by a 9B model after SFT (98.5%).

What makes these harder:
  - renamed + perturbed games: names and numbers differ per task, so the model has to read the file, not recall paths
  - cross-reference: the right value comes from another field ("as fast as the warden", "twice the cleave damage")
  - every-member edits: one request, six list items to change ("give every goblin the mage's health")
  - composite: two or three unrelated edits in one request
  - behavioral: the request is an outcome ("make the fight fair", "fights should last 30 s"), checked by running the
    simulator over 10 seeds; there is no single right value

Every task is verified when it is built: the start fails its checks and the reference edit earns reward 1.0.

    python -m gamelab.rl.hard_tasks --out data/hard --train 800 --sft 480 --heldout 200
"""
import argparse
import collections
import concurrent.futures as cf
import copy
import json
import random
from pathlib import Path

from .. import bench, engines
from .tasks import BASES, EditTask, reward

SEEDS = 10
HEROES = ["ronin", "valkyrie", "paladin", "ranger", "monk", "duelist", "templar", "rogue", "knight", "druid"]
FOES = ["warden", "golem", "lich", "ogre", "hydra", "titan", "wyrm", "colossus", "revenant", "behemoth"]
ABIL = {"dash": ["blink", "lunge", "surge", "sprint", "roll"], "fireball": ["ember_bolt", "firebolt", "flame_lance", "sunspear"],
        "slash": ["cleave", "strike", "rend", "jab", "hack"]}
HEAVY = ["brute", "sumo", "bruiser", "juggernaut", "boulder"]
LIGHT = ["shade", "viper", "wisp", "kestrel", "sparrow"]


# ------------------------------------------------------------------ helpers
def sim_stats(game: dict):
    spec = engines.validate(game).spec
    runs = [engines.run(spec, i, policy=bench.POLICIES["auto"]) for i in range(SEEDS)]
    return collections.Counter(r.outcome for r in runs), sum(r.time for r in runs) / SEEDS


def sim_check(asserts):
    return ("sim", {"seeds": SEEDS, "assert": asserts})


def fmt(v):
    return int(v) if float(v).is_integer() else round(v, 2)


def arena(rng):
    """The arena game with a renamed hero, foe and abilities and perturbed numbers."""
    d = copy.deepcopy(BASES["arena"])
    hero, foe = rng.choice(HEROES), rng.choice(FOES)
    names = {k: rng.choice(v) for k, v in ABIL.items()}
    c, e = d["characters"][0], d["enemies"][0]
    c["name"], e["name"] = hero, foe
    c["health"], c["speed"] = rng.choice([80, 100, 120, 150]), rng.choice([3, 4, 5, 6, 7])
    for ab in c["abilities"]:
        old = ab["name"]
        ab["name"] = names[old]
        if old == "dash":
            ab["cooldown"], ab["distance"] = rng.choice([2, 3, 4]), rng.choice([6, 8, 10, 12])
        elif old == "fireball":
            ab["damage"], ab["cooldown"], ab["range"] = rng.choice([15, 20, 25, 30, 35]), rng.choice([1, 1.5, 2]), rng.choice([12, 15, 18])
        else:
            ab["damage"], ab["cooldown"] = rng.choice([8, 10, 12, 15, 18]), rng.choice([0.6, 0.8, 1.0])
    e["health"], e["speed"] = rng.choice([300, 400, 500, 600, 700]), rng.choice([2, 3, 4])
    e["attack"]["damage"] = rng.choice([6, 8, 9, 10, 12])
    ctx = {"hero": hero, "foe": foe, "dash": names["dash"], "fire": names["fireball"], "slash": names["slash"]}
    return d, ctx


def brawl(rng):
    d = copy.deepcopy(BASES["pro_bending"])
    heavy, light = rng.choice(HEAVY), rng.choice(LIGHT)
    d["characters"][0]["name"], d["characters"][1]["name"] = heavy, light
    d["teams"] = {"red": [{"character": heavy}], "blue": [{"character": light}]}
    return d, {"heavy": heavy, "light": light}


def ab(d, ctx, key):
    return next(a for a in d["characters"][0]["abilities"] if a["name"] == ctx[key])


# ------------------------------------------------------------------ atomic edits (for composite tasks)
def atom(rng, d, ctx, used):
    """One small edit on a renamed arena game. Returns (request, checks, allowed, solution) or None if it collides."""
    h, f = ctx["hero"], ctx["foe"]
    kind = rng.choice(["set", "set", "rel", "add_ability", "remove", "rule"])
    if kind in ("set", "rel"):
        fields = [(f"the {h}'s health", f"characters[{h}].health", 60, 300), (f"the {h}'s speed", f"characters[{h}].speed", 2, 10),
                  (f"the {ctx['fire']} damage", f"characters[{h}].abilities[{ctx['fire']}].damage", 5, 80),
                  (f"the {ctx['dash']} cooldown", f"characters[{h}].abilities[{ctx['dash']}].cooldown", 1, 8),
                  (f"the {ctx['slash']} damage", f"characters[{h}].abilities[{ctx['slash']}].damage", 4, 40),
                  (f"the {f}'s health", f"enemies[{f}].health", 100, 2000), (f"the {f}'s speed", f"enemies[{f}].speed", 1, 8),
                  (f"the {f}'s attack damage", f"enemies[{f}].attack.damage", 2, 40)]
        what, path, lo, hi = rng.choice(fields)
        if path in used or any(path.startswith(u + ".") for u in used):
            return None
        cur = bench.get_path(d, path)
        if kind == "set":
            v = cur
            while v == cur:
                v = rng.randint(lo, hi)
            req = rng.choice(["set {w} to {v}", "change {w} to {v}", "make {w} {v}"]).format(w=what, v=v)
        else:
            p, sign = rng.choice([10, 20, 25, 50]), rng.choice([1, -1])
            v = round(cur * (1 + sign * p / 100), 4)
            req = f"{'raise' if sign > 0 else 'lower'} {what} by {p}%"
        used.add(path)
        return req, [(path, v)], [path], f"set {path} = {fmt(v)}"
    if kind == "add_ability":
        if f"characters[{h}].abilities" in used:
            return None
        k = rng.choice(["heal", "aoe"])
        name = rng.choice({"heal": ["mend", "second_wind", "bandage"], "aoe": ["nova", "ground_slam", "whirlwind"]}[k])
        cd = rng.choice([2, 4, 6, 10])
        new = {"name": name, "type": k, "cooldown": cd}
        if k == "heal":
            new["amount"] = rng.choice([10, 25, 40])
            req = f"give the {h} a heal called {name} that restores {new['amount']} health every {cd}s"
        else:
            new["damage"], new["radius"] = rng.choice([10, 20, 30]), rng.choice([2, 3, 4])
            req = f"give the {h} an area attack {name} doing {new['damage']} damage within {new['radius']} units, {cd}s cooldown"
        used.add(f"characters[{h}].abilities")
        checks = [(f"characters[{h}].abilities[{name}].{key}", val) for key, val in new.items() if key != "name"]
        return req, checks, [f"characters[{h}].abilities[{name}]"], f"add characters[{h}].abilities = {json.dumps(new)}"
    if kind == "remove":
        if f"characters[{h}].abilities" in used:
            return None
        n = ctx[rng.choice(["dash", "fire", "slash"])]
        used.add(f"characters[{h}].abilities")
        return f"remove the {h}'s {n}", [(f"characters[{h}].abilities[{n}]", "missing")], [f"characters[{h}].abilities[{n}]"], \
            f"remove characters[{h}].abilities[{n}]"
    if f"enemies[{f}].behavior" in used:
        return None
    pct, act = rng.choice([20, 25, 30, 50]), rng.choice(["teleport", "enrage", "flee"])
    rule = {"when": f"health < {pct}%", "action": act}
    if act == "enrage":
        rule["amount"] = rng.choice([1.5, 2])
    verb = {"teleport": "teleport away", "enrage": f"enrage (damage x{rule.get('amount')})", "flee": "run away"}[act]
    used.add(f"enemies[{f}].behavior")
    return f"when the {f} drops below {pct}% health it should {verb}", [("any", f"enemies[{f}].behavior", rule)], \
        [f"enemies[{f}].behavior"], f"add enemies[{f}].behavior = {json.dumps(rule)}"


def composite(rng):
    d, ctx = arena(rng)
    used, parts = set(), []
    want = rng.choice([2, 3])
    while len(parts) < want:
        a = atom(rng, d, ctx, used)
        if a:
            parts.append(a)
    req = "; ".join(p[0] for p in parts)
    req = req[0].upper() + req[1:] + "."
    return EditTask(req, "arena", sum((p[2] for p in parts), []), sum((p[1] for p in parts), []), d,
                    "\n".join(p[3] for p in parts), kind=f"composite{want}")


# ------------------------------------------------------------------ cross-reference
def cross_ref(rng):
    d, ctx = arena(rng)
    h, f = ctx["hero"], ctx["foe"]
    c, e = d["characters"][0], d["enemies"][0]
    fire, slash, dash = ab(d, ctx, "fire"), ab(d, ctx, "slash"), ab(d, ctx, "dash")
    opts = []
    if c["speed"] != e["speed"]:
        opts.append((f"Make the {h} exactly as fast as the {f}.", f"characters[{h}].speed", e["speed"]))
    k = rng.choice([2, 3])
    if fire["damage"] != k * slash["damage"]:
        opts.append((f"The {ctx['fire']} should do {k} times the {ctx['slash']}'s damage.",
                     f"characters[{h}].abilities[{ctx['fire']}].damage", k * slash["damage"]))
    m = rng.choice([3, 4, 5, 6])
    if e["health"] != m * c["health"]:
        opts.append((f"Give the {f} {m} times the {h}'s health.", f"enemies[{f}].health", m * c["health"]))
    if dash["cooldown"] != fire["cooldown"]:
        opts.append((f"Make the {ctx['dash']} cooldown match the {ctx['fire']} cooldown.",
                     f"characters[{h}].abilities[{ctx['dash']}].cooldown", fire["cooldown"]))
    if e["attack"]["damage"] != slash["damage"]:
        opts.append((f"The {f} should hit exactly as hard as the {h}'s {ctx['slash']}.", f"enemies[{f}].attack.damage", slash["damage"]))
    req, path, v = rng.choice(opts)
    return EditTask(req, "arena", [path], [(path, v)], d, f"set {path} = {fmt(v)}", kind="cross_ref")


def every_member(rng):
    """Swarm: one request, six goblins to change, each starting from a different value."""
    d = copy.deepcopy(BASES["swarm"])
    gobs = d["enemies"]
    for g in gobs:
        g["health"], g["speed"] = rng.choice([30, 35, 40, 45, 50, 60]), rng.choice([3, 4, 5, 6])
        g["attack"]["damage"] = rng.choice([2, 3, 4, 5])
    mage = d["characters"][0]
    staff = next(a for a in mage["abilities"] if a["name"] == "staff")
    choice = rng.choice(["same_health", "plus_speed", "staff_damage", "half_health"])
    if choice == "same_health":
        req, field, vals = "Give every goblin the same health as the mage.", "health", [mage["health"]] * 6
    elif choice == "plus_speed":
        n = rng.choice([1, 2])
        req, field, vals = f"Make every goblin {n} faster than it is now.", "speed", [g["speed"] + n for g in gobs]
    elif choice == "staff_damage":
        req, field, vals = "Every goblin's attack should do the same damage as the mage's staff.", "attack.damage", [staff["damage"]] * 6
    else:
        req, field, vals = "Halve every goblin's health.", "health", [g["health"] / 2 for g in gobs]
    checks = [(f"enemies[{g['name']}].{field}", v) for g, v in zip(gobs, vals)]
    if all(bench.get_path(d, p) == v for p, v in checks):
        return None
    sol = "\n".join(f"set {p} = {fmt(v)}" for p, v in checks)
    return EditTask(req, "swarm", [f"enemies[{g['name']}]" for g in gobs], checks, d, sol, kind="every_member")


# ------------------------------------------------------------------ behavioral (simulator-checked)
def search(d, path, values, ok):
    """First value of `path` (closest to the current value first) whose game passes `ok(stats)`."""
    cur = bench.get_path(d, path)
    for v in sorted(values, key=lambda x: abs(x - cur)):
        if v == cur:
            continue
        g = copy.deepcopy(d)
        _set(g, path, v)
        if ok(sim_stats(g)):
            return v
    return None


def _set(d, path, v):
    parent, last = path.rsplit(".", 1)
    bench.get_path(d, parent)[last] = v


def brawl_fair(rng):
    d, ctx = brawl(rng)
    heavy, light = ctx["heavy"], ctx["light"]
    if rng.random() < 0.5:
        d["characters"][0]["weight"] = rng.choice([0.8, 1.0, 1.2])  # heavy too light: the light fighter dominates
    else:
        d["characters"][0]["weight"] = rng.choice([3.5, 4.0, 5.0])  # heavy fighter dominates
    out, _ = sim_stats(d)
    red = out["red"]
    if 2 < red < 8:
        return None
    winner, loser = (heavy, light) if red >= 8 else (light, heavy)
    who = rng.choice([winner, loser])
    fair = lambda s: 3 <= s[0]["red"] <= 7
    path = f"characters[{who}].weight"
    v = search(d, path, [0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.2, 2.5, 3.0, 3.5, 4.0, 5.0], fair)
    if v is None:
        path = f"characters[{who}].speed"
        v = search(d, path, [2, 3, 3.5, 4, 5, 6, 7, 8, 10], fair)
    if v is None:
        return None
    req = (f"Right now the {winner} wins {max(red, SEEDS - red)} of {SEEDS} fights. Rebalance so each fighter wins between 3 and 7 "
           f"of {SEEDS}, changing only the {who}.")
    check = sim_check([{"rate": {"outcome": ["red"]}, "min": 0.3, "max": 0.7}])
    return EditTask(req, "pro_bending", [f"characters[{who}]"], [check], d, f"set {path} = {fmt(v)}", kind="brawl_fair")


def brawl_length(rng):
    d, _ = brawl(rng)
    d["game"]["friction"] = rng.choice([1, 1.5, 2])
    _, t = sim_stats(d)
    target = rng.choice([25, 30, 35])
    check = sim_check([{"rate": {"time": {"min": target}}, "min": 0.8}])
    for path, values in [("game.friction", [3, 4, 5, 6, 7, 8, 10, 12]), ("game.platform.radius", [14, 16, 18, 20, 24, 28])]:
        for v in values:
            sol = f"set {path} = {fmt(v)}"
            if reward(EditTask("", "pro_bending", ["game"], [check], d, sol), sol)[0] == 1.0:
                req = (f"Fights are over in about {t:.0f} seconds on average, way too fast. Make at least 8 of {SEEDS} fights last "
                       f"{target} seconds or longer without changing either fighter.")
                return EditTask(req, "pro_bending", ["game"], [check], d, sol, kind="brawl_length")
    return None


def arena_balance(rng):
    d, ctx = arena(rng)
    h, f = ctx["hero"], ctx["foe"]
    e = d["enemies"][0]
    if rng.random() < 0.5:
        e["health"] = rng.choice([150, 200, 250])  # too easy
    else:
        e["attack"]["damage"] = rng.choice([30, 40, 50])  # too hard
        e["health"] = rng.choice([800, 1000, 1200])
    out, _ = sim_stats(d)
    wins = out["win"]
    if 4 <= wins <= 7:
        return None
    lo, hi = 4, 7
    ok = lambda s: lo <= s[0]["win"] <= hi
    for path, values in [(f"enemies[{f}].health", [100, 200, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000]),
                         (f"enemies[{f}].attack.damage", [4, 6, 8, 10, 12, 15, 20, 25, 30, 40])]:
        v = search(d, path, values, ok)
        if v is not None:
            req = (f"The {h} beats the {f} in {wins} of {SEEDS} fights. Tune it so the {h} wins between {lo} and {hi} of {SEEDS}, "
                   f"changing only the {f}.")
            check = sim_check([{"rate": {"outcome": ["win"]}, "min": lo / SEEDS, "max": hi / SEEDS}])
            return EditTask(req, "arena", [f"enemies[{f}]"], [check], d, f"set {path} = {fmt(v)}", kind="arena_balance")
    return None


def arena_length(rng):
    d, ctx = arena(rng)
    h, f = ctx["hero"], ctx["foe"]
    d["enemies"][0]["health"] = rng.choice([150, 200, 250])
    _, t = sim_stats(d)
    target = rng.choice([30, 40])
    check = sim_check([{"rate": {"time": {"min": target}}, "min": 0.7}, {"rate": {"outcome": ["win"]}, "min": 0.5}])
    for v in [400, 500, 600, 700, 800, 1000, 1200, 1500]:
        sol = f"set enemies[{f}].health = {v}"
        t2 = EditTask("", "arena", [f"enemies[{f}]"], [check], d, sol)
        if reward(t2, sol)[0] == 1.0:
            req = (f"Fights against the {f} end after about {t:.0f} seconds. Make at least 7 of {SEEDS} fights last {target} seconds or "
                   f"more, but the {h} must still win at least half of them. Only change the {f}.")
            return EditTask(req, "arena", [f"enemies[{f}]"], [check], d, sol, kind="arena_length")
    return None


# ------------------------------------------------------------------ mix + verification
MIX = [(composite, 0.25), (cross_ref, 0.15), (every_member, 0.15), (brawl_fair, 0.15), (brawl_length, 0.1),
       (arena_balance, 0.12), (arena_length, 0.08)]


def gen_hard(rng):
    while True:
        r, acc = rng.random(), 0.0
        for fn, w in MIX:
            acc += w
            if r < acc:
                break
        t = fn(rng)
        if t is None:
            continue
        noop = f"set game.seed = {t.start['game'].get('seed', 1)}"  # leaves the start file unchanged
        if reward(t, t.solution)[0] == 1.0 and reward(t, noop)[0] < 1.0:  # reference passes, untouched start fails
            return t


def _build(args):
    seed, n = args
    rng = random.Random(seed)
    return [gen_hard(rng) for _ in range(n)]


def dataset(n, seed, workers=8):
    chunks = [(seed * 1000 + i, n // workers + (i < n % workers)) for i in range(workers)]
    with cf.ProcessPoolExecutor(workers) as ex:
        return [t for part in ex.map(_build, chunks) for t in part]


def save(ts, path):
    with open(path, "w") as fh:
        for t in ts:
            fh.write(json.dumps({"prompt": t.prompt, "base": t.base, "allowed": t.allowed, "checks": t.checks, "start": t.start,
                                 "solution": t.solution, "kind": t.kind}) + "\n")


def load(path):
    return [EditTask(**json.loads(line)) for line in open(path)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/hard")
    p.add_argument("--train", type=int, default=800)
    p.add_argument("--sft", type=int, default=480)
    p.add_argument("--heldout", type=int, default=200)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, n, seed in [("heldout", a.heldout, 12345), ("sft", a.sft, 99), ("train", a.train, 7)]:
        ts = dataset(n, seed)
        save(ts, out / f"{name}.jsonl")
        print(name, len(ts), dict(collections.Counter(t.kind for t in ts)), flush=True)


if __name__ == "__main__":
    main()
