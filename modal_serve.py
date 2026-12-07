"""Host the GRPO-trained Qwen3.5-9B game editor on Modal, plus the simulate-and-revise eval.

    modal deploy modal_serve.py                                   # web endpoint for the demo page
    modal run modal_serve.py::evaluate --turns 3                  # held-out eval with the simulate loop

The GPU scales to zero after 5 idle minutes (no charge while nobody uses it); at most one container runs.
"""
import json

import modal

app = modal.App("gamelab-serve")
runs = modal.Volume.from_name("gamelab-runs")
hf_cache = modal.Volume.from_name("gamelab-hf-cache")
ADAPTER = "/runs/qwen35-9b-hard/best_adapter"

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "build-essential")
    .uv_pip_install("unsloth", "unsloth_zoo", "pyyaml", "pydantic", "fastapi[standard]")
    .env({"PYTHONPATH": "/root/gamelab/src", "HF_HOME": "/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir("src", "/root/gamelab/src")
    .add_local_dir("games", "/root/gamelab/games")
    .add_local_dir("data", "/root/gamelab/data")
)


@app.cls(image=image, gpu="L40S", volumes={"/runs": runs, "/hf": hf_cache}, scaledown_window=300, max_containers=1,
         timeout=1800)
class Editor:
    @modal.enter()
    def load(self):
        from unsloth import FastLanguageModel
        self.model, proc = FastLanguageModel.from_pretrained(model_name=ADAPTER, max_seq_length=4096,
                                                             load_in_4bit=False, load_in_16bit=True)
        self.tok = getattr(proc, "tokenizer", proc)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        FastLanguageModel.for_inference(self.model)

    def generate(self, convos, max_new_tokens=256):
        import torch
        texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                 for m in convos]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        return self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    @modal.method()
    def eval_tasks(self, rows, turns):
        from gamelab.rl import loop, tasks
        out = []
        for r in rows:
            t = tasks.EditTask(**r)
            trace = loop.run(self.generate, t.start, t.game_yaml(), t.prompt, turns)
            out.append({"kind": t.kind, "reward": tasks.reward(t, trace[-1]["edit"])[0],
                        "first": tasks.reward(t, trace[0]["edit"])[0], "turns": len(trace), "trace": trace})
        return out

    @modal.asgi_app()
    def web(self):
        import yaml
        from fastapi import FastAPI, HTTPException
        from fastapi.middleware.cors import CORSMiddleware
        from pydantic import BaseModel

        from gamelab.rl import loop
        from gamelab.rl.tasks import BASES

        api = FastAPI()
        api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

        class Req(BaseModel):
            game: str = "pro_bending"
            request: str
            turns: int = 1

        @api.get("/health")
        def health():
            return {"ok": True}

        @api.post("/edit")
        def edit(r: Req):
            if r.game not in BASES or not 0 < len(r.request) <= 400:
                raise HTTPException(400, "game must be arena, swarm or pro_bending; request 1-400 chars")
            g = BASES[r.game]
            game_yaml = yaml.safe_dump(g, sort_keys=False, default_flow_style=None, width=120)
            _, before = loop.simulate(g, "set game.seed = 1")
            return {"before": before, "trace": loop.run(self.generate, g, game_yaml, r.request, max(1, min(r.turns, 3)))}

        return api


@app.local_entrypoint()
def evaluate(turns: int = 3, n: int = 200):
    from pathlib import Path
    rows = [json.loads(l) for l in open("data/hard/heldout.jsonl")][:n]
    res = Editor().eval_tasks.remote(rows, turns)
    kinds = {}
    for r in res:
        kinds.setdefault(r["kind"], []).append(r)
    summary = {"turns": turns, "n": len(res),
               "first_turn_accuracy": round(sum(r["first"] == 1.0 for r in res) / len(res), 3),
               "accuracy": round(sum(r["reward"] == 1.0 for r in res) / len(res), 3),
               **{f"acc_{k}": round(sum(r["reward"] == 1.0 for r in v) / len(v), 3) for k, v in sorted(kinds.items())},
               "mean_turns": round(sum(r["turns"] for r in res) / len(res), 2)}
    out = Path("runs/simloop")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"turns{turns}-n{len(res)}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res))
    (out / f"turns{turns}-n{len(res)}-summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
