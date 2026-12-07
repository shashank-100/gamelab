# Results

## Head-to-head: 9B GRPO vs Claude Opus 5.5 (2026-12-07)

Claude Opus 5.5 (effort medium, headless Claude Code, no tools) on the same 200 held-out hard tasks as Experiment E,
with the same system prompt, user message and checker (`tools/eval_claude.py`). One shot each, like the 9B model.
Results: `runs/claude-hard/`. Equivalent API cost $2.60 for 200 tasks.

| Task kind | 9B base | 9B + SFT | **9B + GRPO** | Opus 5.5 |
|---|---|---|---|---|
| cross_ref | 97% | 100% | 100% | 100% |
| composite (2 edits) | 78% | 100% | 100% | 91% |
| composite (3 edits) | 66% | 100% | 100% | 86% |
| every_member | 74% | 100% | 100% | 96% |
| arena_length | 0% | 100% | 100% | 77% |
| brawl_length | 0% | 46% | 100% | 96% |
| brawl_fair | 7% | 41% | **85%** | 37% |
| arena_balance | 13% | 27% | 27% | 0% |
| **Overall** | 50% | 80% | **92.5%** | **78%** |
| Invalid edits | 21.5% | 0% | 0% | 8.5% |

- Reading and editing the file is easy for Opus; it loses on requests whose answer depends on how numbers play out in
  the simulator (fairness, balance), which is exactly what GRPO with simulator rewards teaches the small model.
- Neither model solves arena_balance one shot; it needs simulating, not guessing (see the simulate loop below).

## Experiment E — Qwen3.5-9B tab model on a GPU, easy and hard edit tasks (2026-12-01)

Unsloth + TRL on one Modal H100 (`modal_train.py`, `src/gamelab/rl/train_unsloth.py`, guide in `docs/MODAL-TRAINING.md`).
Qwen3.5-9B (post-trained, thinking off), bf16 LoRA r = 16 on all linear layers. SFT, then GRPO with 8 samples per request,
8 requests per step, lr 1e-5, KL β = 0, grad clip 0.1. Reward = `gamelab.rl.tasks.reward`, now with simulator checks.
Held-out: 200 tasks, greedy decoding, disjoint seeds from SFT and RL data.

**Easy tasks (the Experiment D generator): saturated.**

| Stage | Accuracy | Invalid edits |
|---|---|---|
| Base | 87.5% | 8.5% |
| After SFT (60 steps, ~4 min) | 98.5% | 0% |

GRPO then logged `frac_reward_zero_std = 1.0` (every sample in every group scored 1.0, so no advantage and no gradient).
Stopped at step 12; nothing left for RL to learn.

**Hard tasks (`src/gamelab/rl/hard_tasks.py`, `data/hard/`).** Renamed and perturbed games, cross-references, six-member
edits, 2–3 edits per request, and behavioural requests checked by simulating 10 seeds ("make the fight fair: each side wins
3–7 of 10", "make 8 of 10 fights last 35 s"). Every task is verified when built: the untouched start fails and a reference
edit found by searching the simulator scores 1.0. 200 held-out, 480 SFT, 800 RL tasks.

| Task kind | Base | After SFT (30 steps) | GRPO step 25 | GRPO step 50 | GRPO step 75 | **Final (best)** |
|---|---|---|---|---|---|---|
| cross_ref | 97% | 100% | 100% | 100% | 100% | 100% |
| composite (2 edits) | 78% | 100% | 100% | 100% | 100% | 100% |
| composite (3 edits) | 66% | 100% | 100% | 100% | 100% | 100% |
| every_member | 74% | 100% | 100% | 100% | 100% | 100% |
| arena_length | 0% | 100% | 100% | 92% | 92% | 100% |
| brawl_length | 0% | 46% | 100% | 100% | 100% | **100%** |
| brawl_fair | 7% | 41% | 78% | 78% | 81% | **85%** |
| arena_balance | 13% | 27% | 33% | 20% | 20% | 27% |
| **Overall** | **50%** (21.5% invalid) | **80%** (0% invalid) | 92% | 90.5% | 91% | **92.5%** |

- SFT solves everything that is reading and editing the file (to 100%) and removes invalid edits.
- GRPO solves most of what SFT can't: predicting what an edit does in play. brawl_length 46% → 100%, brawl_fair 41% → 85%.
- arena_length jumps 0% → 100% with SFT alone: likely a rule of thumb from the references (set the foe's health to ~500)
  that happens to work for these games, not real prediction.
- arena_balance (make the hero win 4–7 of 10, changing only the foe) stays at 20–33%: the open problem.
- Training reward rose from 0.84 (first 10 steps) to 0.96 (last 10); the share of all-same groups rose from 76% to 97%,
  so RL ran out of signal by the end. Harder balance tasks or a multi-turn simulate tool are the next step.
- Total 27.5 min on the H100 including evals. Logs: `runs/` (not committed), Modal volume `gamelab-runs/qwen35-9b-hard`.

## Experiment D — RL on a small "tab model" (2026-11-14)

Qwen2.5-0.5B-Instruct + LoRA (rank 16, 16 layers), on an 8 GB Apple M3 with MLX. The model writes edits in a tiny edit
language (`set` / `add` / `remove` lines) instead of rewriting the game file. Reward = the GameLab checker: 1.0 if the edit
validates, does what was asked and touches nothing else; partial credit for some checks; -0.5 for unparseable edits or
invalid games. 60 held-out procedural tasks, disjoint from training.

| Stage | Accuracy | Mean reward | Invalid edits |
|---|---|---|---|
| Base model | 5% | -0.43 | 95% |
| + SFT warm-up (40 steps x 8 reference edits, lr 1e-4) | 65% | 0.58 | 13% |
| + GRPO (30 steps x 4 requests x 6 samples, lr 1e-5), best checkpoint (step 20) | **70%** | **0.69** | **3%** |
| GRPO final step (30) | 62% | 0.55 | 13% |

- SFT teaches the format; GRPO removes most invalid edits (13% -> 3%) and adds 5 points of accuracy.
- GRPO at lr 1e-4 collapsed to 0%. At 1e-5 with held-out checks every 10 steps it improves, then drifts after step 20,
  so the best checkpoint is kept and the last-step number is reported alongside it. Logs: `docs/runs/experiment_d_*`.
- On an 8 GB Mac: project only completion positions onto the 152k vocabulary, evaluate accumulated gradients eagerly,
  and clear MLX's cache after generation, or training swaps.

## v2 brawler — 2026-11-13, Claude Opus 5.5 (medium), headless Claude Code, 18 tasks

| Arm | Success | Regressions | Mean turns | Mean tokens | Cost (equiv.) |
|---|---|---|---|---|---|
| B: DSL only | 12/18 (67%) | 0 | 3.1 | ~13.8k | $0.50 |
| C: DSL + validate/simulate | 17/18 (94%) | 0 | 6.0 | 27.7k | $0.85 |

- v2 is not saturated: without feedback, Opus misses 6/18. All six misses are balance or new-character tasks whose answers
  depend on how numbers interact (friction affects heavy fighters, damage % compounds knockback, a bigger platform shifts
  who wins). B's guesses left one side winning 20/20, 20/20, 1/20, 3/20, 3/20 and 16/20.
- Feedback adds 28 points, at 2x tokens. C iterated up to 20 turns on the hardest one (faster fights while staying fair).
- C's only miss is statistical: on b_balance_hercules_op it validated with the simulator's default 5 seeds, the grader
  uses 20, and on 20 seeds red won 14/20. Agents that test their own work overfit to small samples; the simulator tool
  could report confidence intervals, or the prompt could ask for 20-seed checks on balance requests.

## v1 re-run after the code-review fixes — same setup, 20 tasks
B 19/20 (miss: balance_swarm_challenge, fight 14.7s vs >= 15s), C 20/20; mean turns 3.1 vs 5.9, tokens 13.0k vs 27.1k.
The original v1 conclusions hold.

## v1 — 2026-11-13, Claude Opus 5.5 (medium effort), headless Claude Code backend, 20 tasks

| Arm | Success | Regressions | Invalid final | Mean turns | Mean tokens | Mean time | Cost (equiv.) |
|---|---|---|---|---|---|---|---|
| B: DSL only | 19/20 (95%) | 0 | 0 | 3.05 | 12.4k | 14.3s | $0.49 |
| C: DSL + validate/simulate | 20/20 (100%) | 0 | 0 | 5.35 | 23.6k | 17.9s | $0.75 |
| Oracle (reference solutions) | 20/20 | 0 | 0 | — | — | — | — |

By category, B vs C: tune 3/3 vs 3/3, behavior 7/7 vs 7/7, content 4/4 vs 4/4, bugfix 3/3 vs 3/3, **balance 2/3 vs 3/3**.

Findings
- Feedback only matters where the answer can't be read off the request. Every miss without feedback is a balance task
  (B's longer-boss-fight ran 90.4s against a 40-90s target); with the simulator, C iterated 10-14 turns on balance tasks and solved all three.
- Feedback roughly doubles cost (1.9x tokens) and is only needed on ~15% of tasks. A router that enables simulation only for
  balance-style requests would get C's accuracy near B's cost.
- v1 is saturated for a frontier model: 95-100% with zero regressions. It cannot separate strong agents.
  Next version needs multi-step requests, ambiguous designer language, and mechanics the DSL can't express (where the right
  answer is to extend the engine or say it's unsupported).
- Not measured on this backend: tool-call counts (Claude Code's JSON output omits them).
