"""Head-to-head: Claude on the same 200 held-out hard tasks the Qwen3.5-9B tab model is scored on.

Same system prompt, same user message, same checker (gamelab.rl.tasks.reward), one shot, no simulator tool.

    uv run python tools/eval_claude.py --n 5            # cost probe
    uv run python tools/eval_claude.py                  # all 200 -> runs/claude-hard/

--backend cli (default) runs headless Claude Code (`claude -p`, no tools) on your Claude subscription;
--backend api uses ANTHROPIC_API_KEY. No refusal fallback on purpose: a fallback would answer with a different model.
"""
import argparse
import concurrent.futures as cf
import json
import subprocess
import tempfile
import time
from pathlib import Path

from gamelab.rl import hard_tasks, tasks
from gamelab.rl.prompt import SYSTEM

ROOT = Path(__file__).resolve().parents[1]
PRICE = {"claude-opus-5-5": (4.0, 20.0)}  # $ per 1M input / output tokens


CWD = tempfile.mkdtemp(prefix="gamelab-eval-")  # empty dir: no CLAUDE.md or project settings leak into the prompt


def ask_cli(model, effort, t):
    cmd = ["claude", "-p", f"Game file:\n{t.game_yaml()}\nRequest: {t.prompt}", "--model", model, "--effort", effort,
           "--tools", "", "--system-prompt", SYSTEM, "--output-format", "json", "--no-session-persistence",
           "--strict-mcp-config", "--setting-sources", ""]
    for attempt in range(3):
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=CWD, timeout=600)
        try:
            d = json.loads(r.stdout)
            u = d.get("usage", {})
            tin = u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
            return d.get("result", ""), d.get("stop_reason") or ("error" if d.get("is_error") else "end_turn"), tin, u.get("output_tokens", 0), d.get("total_cost_usd", 0)
        except json.JSONDecodeError:
            time.sleep(5 * (attempt + 1))
    return "", "error", 0, 0, 0


def ask(client, model, effort, t):
    msg = client.messages.create(
        model=model, max_tokens=16000, system=SYSTEM, output_config={"effort": effort},
        messages=[{"role": "user", "content": f"Game file:\n{t.game_yaml()}\nRequest: {t.prompt}"}])
    text = "".join(b.text for b in msg.content if b.type == "text")
    return text, msg.stop_reason, msg.usage.input_tokens, msg.usage.output_tokens, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="medium")
    p.add_argument("--backend", choices=["cli", "api"], default="cli")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(ROOT / "runs" / "claude-hard"))
    a = p.parse_args()

    heldout = hard_tasks.load(ROOT / "data" / "hard" / "heldout.jsonl")[:a.n]
    if a.backend == "api":
        import anthropic
        client = anthropic.Anthropic()
        call = lambda t: ask(client, a.model, a.effort, t)
    else:
        call = lambda t: ask_cli(a.model, a.effort, t)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        answers = list(ex.map(call, heldout))
    with cf.ProcessPoolExecutor() as ex:
        scored = list(ex.map(tasks.reward, heldout, [tasks.clean(x[0]) for x in answers]))

    kinds, rows = {}, []
    for i, (t, (text, stop, tin, tout, usd), (r, why)) in enumerate(zip(heldout, answers, scored)):
        kinds.setdefault(t.kind, []).append(r == 1.0)
        rows.append({"i": i, "kind": t.kind, "prompt": t.prompt, "reward": r, "why": why, "stop": stop,
                     "in": tin, "out": tout, "usd": usd, "completion": text})
    tin, tout = sum(x["in"] for x in rows), sum(x["out"] for x in rows)
    pin, pout = PRICE.get(a.model, (0, 0))
    summary = {"model": a.model, "effort": a.effort, "n": len(rows),
               "accuracy": round(sum(x["reward"] == 1.0 for x in rows) / len(rows), 3),
               "invalid_rate": round(sum(x["reward"] < 0 for x in rows) / len(rows), 3),
               **{f"acc_{k}": round(sum(v) / len(v), 3) for k, v in sorted(kinds.items())},
               "refusals": sum(x["stop"] == "refusal" for x in rows),
               "input_tokens": tin, "output_tokens": tout,
               "cost_usd": round(sum(x["usd"] for x in rows), 2) if a.backend == "cli" else round(tin / 1e6 * pin + tout / 1e6 * pout, 2),
               "errors": sum(x["stop"] == "error" for x in rows), "backend": a.backend,
               "minutes": round((time.time() - t0) / 60, 1)}
    tag = f"{a.model}-{a.effort}-n{len(rows)}"
    (out / f"{tag}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    (out / f"{tag}-summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
