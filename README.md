# GameLab

<p align="center"><img src="docs/media/gamelab_pixel_1v1.gif" width="720" alt="Pixel-art replay of a simulated GameLab 1v1: HERCULES, a red heavy grappler, against AKIRA, a blue hooded swordsman, on a round floating arena at sunset, ending in a slow-motion K.O. and RED WINS"></p>
<p align="center"><b><a href="https://shashank-100.github.io/gamelab/docs/demo/pixel.html">▶ Watch it live in your browser</a></b> · <a href="docs/media/gamelab_pixel_1v1.mp4">full MP4</a> · <a href="docs/media/gamelab_3v3.mp4">3D version</a><br><sub>Pixel fighters: our own characters, art generated with Gemini. 3D characters: "Robot Expressive" by Tomás Laulhé (CC0), from the three.js examples.</sub></p>

**Agents change a game by editing a small design file; a deterministic physics simulator is the ground truth.**

**Pixel replay viewer:** `docs/demo/pixel.html`, live at https://shashank-100.github.io/gamelab/docs/demo/pixel.html: the same fights as 2D pixel art, with our own fighters HERCULES (heavy grappler), GAIA (earth shaper) and AKIRA (light striker).

**3D replay viewer:** `docs/demo/index.html`, live at https://shashank-100.github.io/gamelab/docs/demo/ (replays of real simulator runs: 1v1 and 3v3, walls, rocks, channels, ring-outs). Regenerate with `uv run python tools/export_replay.py`.

| | Claude Opus 5.5, spec only | + run the simulator |
|---|---|---|
| Brawler tasks (18) | 12/18 | **17/18** |
| Arena tasks (20) | 19/20 | **20/20** |

Every miss without the simulator is a task where parameters interact (weight, friction, knockback).
RL "tab model": Qwen 0.5B learns to write the edits from the simulator's checker, **5% → 65% (SFT) → 70% (GRPO)**.
On a GPU, Qwen3.5-9B on harder, simulator-checked edit tasks: **50% → 80% (SFT) → 92.5% (GRPO)**; GRPO lifts "make the fight fair" from 41% to 85% ([details](docs/RESULTS.md), [how to run](docs/MODAL-TRAINING.md)).

A character in the DSL (abridged from `games/pro_bending.yaml`):
```yaml
- name: hercules
  weight: 2.0
  speed: 3.5
  abilities:
    - {name: grapple_slam, kind: strike, button: a, damage: 9, knockback: 7, windup: 0.15}
    - {name: rock_wall, kind: wall, button: b, length: 5, duration: 3}
    - {name: earthquake, kind: channel, button: a+b, max_time: 2.0, radius: 4, knockback_max: 22}
```

---

Can agents reliably create and modify game mechanics through a constrained, human-readable DSL instead of editing engine source?

Three layers: the **engine** (`src/gamelab/engine.py`) is agent-owned; the **DSL** (`docs/DSL.md`) is shared by human and agent; **design** (what feels fun) stays with the human.

## Use
```bash
uv run gamelab validate games/arena.yaml          # typed validation with fixable error messages
uv run gamelab sim games/arena.yaml --seeds 10     # headless, deterministic simulation
uv run gamelab sim games/arena.yaml --events       # full event log
uv run gamelab play examples/dungeon_arena.yaml    # WASD move, 1-4 abilities, mouse aims
uv run gamelab shots games/arena.yaml              # headless screenshots
```

## Benchmark
`tasks/<id>/` holds `task.yaml` (designer request, allowed changes, checks), `start.yaml` and a reference `solution.yaml`.
Checks are static (DSL values), behavioral (event-log assertions over 5 seeds of the auto player) and regression
(any change outside `allowed_changes`). `tools/make_tasks.py` regenerates the tasks and proves every start fails and every solution passes.

20 tasks: tune (3), behavior (7), content (4), bugfix (3), balance (3).

## Experiments
```bash
uv run gamelab-agent --arm oracle                                   # harness check, no API: 20/20
uv run gamelab-agent --arm dsl          --model claude-opus-5-5     # B: edit DSL, no feedback
uv run gamelab-agent --arm dsl_feedback --model claude-opus-5-5     # C: + validate_game, simulate_game
```
Metrics per run: success, regression, invalid final file, turns, tool calls, tokens, wall time (`results/<run>/summary.json`).
Arm A (agent edits engine source directly) is GameDevBench (`gamedevbench/`, 333 Godot tasks).
Credentials: `ANTHROPIC_API_KEY`, `.env` in this folder, or `ant auth login`.

## Results (details in docs/RESULTS.md)
- v1 arena (20 tasks): DSL only 19/20, DSL + validate/simulate 20/20 (Claude Opus 5.5).
- v2 brawler (18 tasks): DSL only 12/18, DSL + validate/simulate 17/18. Every miss without feedback is a balance task.
- Experiment D, RL "tab model" (Qwen 0.5B on a laptop): 5% base -> 65% after SFT -> 70% after GRPO.
- Experiment E, Qwen3.5-9B on a Modal H100: easy tasks saturate (87.5% base -> 98.5% SFT, GRPO gets no signal); hard simulator-checked tasks 50% -> 80% SFT -> 92.5% GRPO.

## Brawler (v2)
Ring-out arena fighter: damage %, weight, knockback, walls, orbiting rocks, channeled abilities, jump, J/K/J+K buttons.
`uv run gamelab play games/pro_bending.yaml` (WASD + J/K). Reference: docs/BRAWL.md.

## RL (Experiment D)
`uv run --extra rl python -m gamelab.rl.grpo --sft-steps 40 --steps 30 --out runs/grpo` (Apple silicon, MLX). Claude Code login works as the agent backend: `--backend claude-code`.
