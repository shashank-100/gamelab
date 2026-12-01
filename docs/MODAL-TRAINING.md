# Training the gamelab "tab model" on Modal

Goal: train **Qwen3.5-9B** to write GameLab edits (`set` / `add` / `remove` lines) that pass the GameLab checker,
with **SFT then GRPO**, on one Modal H100. This is Experiment D at a real model size (the laptop run used Qwen2.5-0.5B
with MLX: 5% → 65% → 70%).

## The setup and why

| Choice | Value | Why |
|---|---|---|
| Model | `unsloth/Qwen3.5-9B` (post-trained = instruct model) | Newest dense Qwen that fits RL on one GPU. Qwen3.5 has no separate "-Instruct" repo; the plain name is the instruct model |
| Thinking | off (`enable_thinking=False`) | Edits are 1-3 short lines; reasoning would waste tokens and the reward doesn't need it. For 9B it is off by default anyway |
| Library | Unsloth + TRL (`SFTTrainer`, `GRPOTrainer`) | Unsloth's Qwen3.5 guide: bf16 LoRA for 9B needs ~22 GB, and GRPO works with `fast_inference=False` |
| Generation during RL | Unsloth/transformers, not vLLM | Unsloth's guide: Qwen3.5 GRPO needs `fast_inference=False` |
| Precision | bf16 LoRA, **not** 4-bit | Unsloth: QLoRA is not recommended for Qwen3.5 (quantization differences) |
| LoRA | r = 16, alpha = 32, all linear layers (q, k, v, o, gate, up, down) | Unsloth defaults |
| GPU | 1 × H100 80 GB | 22 GB model + LoRA + 64 sampled completions per step fit comfortably |
| Reward | `gamelab.rl.tasks.reward`, unchanged | 1.0 correct and in scope; 0.25 × checks passed if partly right; 0 if correct but out of scope; −0.5 unparseable or invalid game |
| Data | procedural tasks from `gamelab.rl.tasks.dataset` | Train seed 7, SFT seed 99, held-out seed 12345 (same held-out generator as the laptop run, so numbers are comparable) |

## Files

| File | What it does |
|---|---|
| `modal_train.py` | The Modal app: builds the GPU image, mounts `src/` and `games/`, runs training on an H100 with a hard timeout, saves results to the `gamelab-runs` volume |
| `src/gamelab/rl/train_unsloth.py` | The training script that runs inside the container: load model → base eval → SFT → eval → GRPO with held-out evals → keep the best adapter → summary |
| `docs/MODAL-TRAINING.md` | This file |

## Step by step

### 0. Prerequisites (done)
- Modal CLI installed and logged in (`modal profile current` → `shashanktcoding`).
- No Hugging Face token needed: Qwen3.5-9B is Apache-2.0 and public.

### 1. Smoke test (about 10 min, about $1)
Same code path, tiny model and a few steps, to catch install or API errors before paying for the real run.
```bash
cd ~/gamelab
modal run modal_train.py --model unsloth/Qwen3.5-0.8B --name smoke --sft-steps 5 --grpo-steps 3 --eval-n 16
```
Pass condition: the log shows `base`, `after_sft`, a GRPO step with a reward, and `final`, and `summary.json` is written.

### 2. Full run (about 1.5–2.5 h, about $6–10)
```bash
modal run --detach modal_train.py --name qwen35-9b --sft-steps 60 --grpo-steps 120 --eval-n 200
```
- `--detach`: the job keeps running if the laptop sleeps. It still stops on its own.
- **Auto-release:** the function has a hard `timeout` (4 h). When training ends or the timeout hits, the container
  exits and the GPU is released. Nothing stays running.
- What happens inside:
  1. Load Qwen3.5-9B in bf16, add LoRA.
  2. **Base eval** on 200 held-out tasks (greedy).
  3. **SFT warm-up**: 60 steps × 16 reference edits, lr 1e-4, loss only on the edit.
  4. **Eval after SFT.**
  5. **GRPO**: each step = 8 requests × 8 sampled edits (temperature 1.0), scored by the checker,
     advantages normalized within each request's group, lr 1e-5, 120 steps.
     Held-out eval every 30 steps; the best adapter by held-out mean reward is kept.
  6. **Final eval**, `summary.json`, adapters saved.

### 3. Watch it
```bash
modal app list                       # is it running?
modal app logs gamelab-train         # live log: one JSON line per eval / step
```

### 4. Get the results
```bash
modal volume get gamelab-runs qwen35-9b ./runs/
cat runs/qwen35-9b/summary.json
```
`runs/<name>/` contains `log.jsonl` (every step and eval), `summary.json` (base / after SFT / best / final),
`best_adapter/` and `final_adapter/` (LoRA weights).

### 5. Read the result
Compare with the laptop run (same held-out generator, 60 tasks there vs 200 here):

| Stage | Laptop: Qwen2.5-0.5B | Modal: Qwen3.5-9B |
|---|---|---|
| Base | 5% accuracy, 95% invalid | 87.5% (easy) · 50% (hard) |
| After SFT | 65%, 13% invalid | 98.5% (easy) · 80% (hard) |
| After GRPO (best) | 70%, 3% invalid | no signal (easy, stopped) · **92.5%** (hard) |

What to look for: a 9B base model should already write many valid edits from the prompt alone, so the
interesting numbers are how much SFT and GRPO add on top, and whether GRPO lowers the invalid rate further.

## Costs and safety
- H100 on Modal is about $4/hour, billed per second only while the container runs.
- Hard stop: 4 h timeout on the function. The smoke run uses the same timeout.
- To stop early: `modal app stop gamelab-train`.

## Hard tasks
Run with `modal run --detach modal_train.py --name qwen35-9b-hard --tasks hard --sft-steps 30 --grpo-steps 100 --eval-every 25 --max-completion 256`.
Build the task set first with `PYTHONPATH=src python -m gamelab.rl.hard_tasks --out data/hard` (about 5 min on 8 cores). Full results: `docs/RESULTS.md`, Experiment E.
