"""Experiment D on a GPU: SFT then GRPO on Qwen3.5 with Unsloth + TRL, rewarded by the GameLab checker. Runs on Modal.

    python -m gamelab.rl.train_unsloth --model unsloth/Qwen3.5-9B --out /runs/qwen35-9b --sft-steps 60 --grpo-steps 120

Base eval -> SFT on reference edits -> eval -> GRPO (held-out eval every --eval-every steps, best adapter kept) -> final eval.
Held-out tasks use the laptop run's generator seed (12345); training (7) and SFT (99) seeds are disjoint from it.
See docs/MODAL-TRAINING.md.
"""
import argparse
import concurrent.futures as cf
import dataclasses
import json
import multiprocessing as mp
import time
from pathlib import Path

from unsloth import FastLanguageModel  # must be imported before trl/transformers so its patches apply

import torch
from datasets import Dataset
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

from . import hard_tasks, tasks
from .prompt import SYSTEM

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def render(tok, t: tasks.EditTask) -> str:
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Game file:\n{t.game_yaml()}\nRequest: {t.prompt}"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def config(cls, **kw):
    """Build a TRL config, dropping options this TRL version doesn't have (their names change between releases)."""
    names = {f.name for f in dataclasses.fields(cls)}
    dropped = sorted(k for k in kw if k not in names)
    if dropped:
        print(json.dumps({"config": cls.__name__, "dropped_unknown_options": dropped}), flush=True)
    return cls(**{k: v for k, v in kw.items() if k in names})


class Run:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.logf = open(self.out / "log.jsonl", "a")
        self.model, proc = FastLanguageModel.from_pretrained(
            model_name=a.model, max_seq_length=a.max_seq_length, load_in_4bit=False, load_in_16bit=True,
            full_finetuning=False, fast_inference=False)
        self.tok = getattr(proc, "tokenizer", proc)  # Qwen3.5 is a VLM: from_pretrained may return a processor
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = FastLanguageModel.get_peft_model(
            self.model, r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0, bias="none", target_modules=TARGETS,
            use_gradient_checkpointing="unsloth", random_state=3407)
        if a.tasks == "hard":  # pre-built, verified sets (python -m gamelab.rl.hard_tasks); sim checks make them slow to generate
            d = Path(a.data)
            self.heldout = hard_tasks.load(d / "heldout.jsonl")[:a.eval_n]
            self.sft_set, self.train_set = hard_tasks.load(d / "sft.jsonl"), hard_tasks.load(d / "train.jsonl")
        else:
            self.heldout = tasks.dataset(a.eval_n, seed=12345)
            self.sft_set = tasks.dataset(a.sft_steps * a.sft_batch, seed=99)
            self.train_set = None
        self.pool = cf.ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"))  # simulator-checked rewards
        self.best = None
        self.t0 = time.time()

    def log(self, rec):
        rec = {**rec, "elapsed_min": round((time.time() - self.t0) / 60, 1)}
        print(json.dumps(rec), flush=True)
        self.logf.write(json.dumps(rec) + "\n")
        self.logf.flush()

    @torch.no_grad()
    def evaluate(self, label):
        FastLanguageModel.for_inference(self.model)
        self.tok.padding_side = "left"
        rs, kinds = [], {}
        for i in range(0, len(self.heldout), self.a.eval_batch):
            batch = self.heldout[i:i + self.a.eval_batch]
            enc = self.tok([render(self.tok, t) for t in batch], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.model.device)
            out = self.model.generate(**enc, max_new_tokens=self.a.max_completion, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
            texts = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for t, r in zip(batch, self.pool.map(tasks.score_pair, list(zip(batch, texts)))):
                rs.append(r)
                k = t.kind or t.solution.split()[0]  # task family, or set / add / remove for the easy set
                kinds.setdefault(k, []).append(r == 1.0)
        FastLanguageModel.for_training(self.model)
        self.tok.padding_side = "right"
        rec = {"label": label, "n": len(rs), "accuracy": round(sum(r == 1.0 for r in rs) / len(rs), 3),
               "mean_reward": round(sum(rs) / len(rs), 3), "invalid_rate": round(sum(r < 0 for r in rs) / len(rs), 3),
               **{f"acc_{k}": round(sum(v) / len(v), 3) for k, v in sorted(kinds.items())}}
        self.log(rec)
        return rec

    def keep_if_best(self, rec):
        if self.best is None or rec["mean_reward"] > self.best["mean_reward"]:
            self.best = rec
            self.model.save_pretrained(str(self.out / "best_adapter"))
            self.log({"saved_best_adapter": rec["label"]})

    def sft(self):
        data = self.sft_set[:self.a.sft_steps * self.a.sft_batch]
        ds = Dataset.from_list([{"prompt": render(self.tok, t), "completion": t.solution} for t in data])
        args = config(SFTConfig, output_dir=str(self.out / "sft_ckpt"), max_steps=self.a.sft_steps,
                      per_device_train_batch_size=self.a.sft_batch, gradient_accumulation_steps=1,
                      learning_rate=self.a.sft_lr, warmup_steps=5, lr_scheduler_type="linear", optim="adamw_8bit",
                      weight_decay=0.0, logging_steps=5, bf16=True, max_length=self.a.max_seq_length,
                      completion_only_loss=True, save_strategy="no", report_to="none", seed=3407)
        trainer = SFTTrainer(model=self.model, args=args, train_dataset=ds, processing_class=self.tok,
                             callbacks=[LogCallback(self, "sft")])
        trainer.train()

    def grpo(self):
        a = self.a
        prompts_per_step = a.grpo_batch // a.num_generations * a.grad_accum
        n = a.grpo_steps * prompts_per_step
        train = (self.train_set * (n // len(self.train_set) + 1))[:n] if self.train_set else tasks.dataset(n, seed=7)
        ds = Dataset.from_list([{"prompt": render(self.tok, t), "idx": i} for i, t in enumerate(train)])

        def checker_reward(prompts, completions, idx, **kw):
            return list(self.pool.map(tasks.score_pair, [(train[i], c) for i, c in zip(idx, completions)]))

        args = config(GRPOConfig, output_dir=str(self.out / "grpo_ckpt"), max_steps=a.grpo_steps,
                      per_device_train_batch_size=a.grpo_batch, gradient_accumulation_steps=a.grad_accum,
                      num_generations=a.num_generations, learning_rate=a.rl_lr, lr_scheduler_type="constant",
                      warmup_ratio=0.0, optim="adamw_8bit", weight_decay=0.0, max_grad_norm=0.1, beta=0.0,
                      temperature=1.0, max_completion_length=a.max_completion, max_prompt_length=a.max_seq_length,
                      logging_steps=1, bf16=True, save_strategy="no", report_to="none", seed=3407,
                      shuffle_dataset=False, log_completions=False)
        trainer = GRPOTrainer(model=self.model, reward_funcs=[checker_reward], args=args, train_dataset=ds,
                              processing_class=self.tok, callbacks=[LogCallback(self, "grpo"), EvalCallback(self)])
        trainer.train()


class LogCallback(TrainerCallback):
    KEEP = ("loss", "reward", "reward_std", "learning_rate", "grad_norm", "kl", "completions/mean_length",
            "frac_reward_zero_std", "rewards/checker_reward/mean")

    def __init__(self, run, phase):
        self.run, self.phase = run, phase

    def on_log(self, args, state, control, logs=None, **kw):
        if logs:
            rec = {k: round(v, 4) if isinstance(v, float) else v for k, v in logs.items() if k in self.KEEP}
            if rec:
                self.run.log({"phase": self.phase, "step": state.global_step, **rec})


class EvalCallback(TrainerCallback):
    def __init__(self, run):
        self.run = run

    def on_step_end(self, args, state, control, **kw):
        n = self.run.a.eval_every
        if state.global_step % n == 0 and state.global_step < self.run.a.grpo_steps:
            self.run.keep_if_best(self.run.evaluate(f"grpo_step{state.global_step}"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unsloth/Qwen3.5-9B")
    p.add_argument("--tasks", choices=["easy", "hard"], default="easy")
    p.add_argument("--data", default="data/hard")
    p.add_argument("--workers", type=int, default=8, help="processes scoring rewards (the simulator runs on CPU)")
    p.add_argument("--out", required=True)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--max-seq-length", type=int, default=2048)
    p.add_argument("--max-completion", type=int, default=128)
    p.add_argument("--eval-n", type=int, default=200)
    p.add_argument("--eval-batch", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=30)
    p.add_argument("--sft-steps", type=int, default=60)
    p.add_argument("--sft-batch", type=int, default=16)
    p.add_argument("--sft-lr", type=float, default=1e-4)
    p.add_argument("--grpo-steps", type=int, default=120)
    p.add_argument("--grpo-batch", type=int, default=16, help="completions per device batch")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--num-generations", type=int, default=8, help="samples per request (the GRPO group)")
    p.add_argument("--rl-lr", type=float, default=1e-5)
    a = p.parse_args()

    run = Run(a)
    run.log({"args": vars(a), "gpu": torch.cuda.get_device_name(0)})
    base = run.evaluate("base")
    after_sft = None
    if a.sft_steps:
        run.sft()
        after_sft = run.evaluate("after_sft")
        run.keep_if_best(after_sft)
    else:
        run.keep_if_best(base)
    if a.grpo_steps:
        run.grpo()
    final = run.evaluate("final")
    run.model.save_pretrained(str(run.out / "final_adapter"))
    run.keep_if_best(final)
    summary = {"model": a.model, "base": base, "after_sft": after_sft, "best": run.best, "final": final, "args": vars(a),
               "minutes": round((time.time() - run.t0) / 60, 1)}
    (run.out / "summary.json").write_text(json.dumps(summary, indent=2))
    run.log({"done": True, "best": run.best["label"]})


if __name__ == "__main__":
    main()
