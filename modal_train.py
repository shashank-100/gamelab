"""Run gamelab RL training (src/gamelab/rl/train_unsloth.py) on a Modal H100. See docs/MODAL-TRAINING.md.

    modal run modal_train.py --model unsloth/Qwen3.5-0.8B --name smoke --sft-steps 5 --grpo-steps 3 --eval-n 16
    modal run --detach modal_train.py --name qwen35-9b --sft-steps 60 --grpo-steps 120 --eval-n 200

The GPU is released when training ends or after the 4 h timeout, whichever comes first.
Results: `modal volume get gamelab-runs <name> ./runs/`
"""
import subprocess

import modal

app = modal.App("gamelab-train")
runs = modal.Volume.from_name("gamelab-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("gamelab-hf-cache", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "build-essential")
    .uv_pip_install("unsloth", "unsloth_zoo", "datasets", "pyyaml", "pydantic")
    .env({"PYTHONPATH": "/root/gamelab/src", "HF_HOME": "/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir("src", "/root/gamelab/src")
    .add_local_dir("games", "/root/gamelab/games")
    .add_local_dir("data", "/root/gamelab/data")
)


@app.function(image=image, gpu="H100", cpu=8, timeout=4 * 3600, volumes={"/runs": runs, "/hf": hf_cache})
def train(args: list[str]):
    try:
        subprocess.run(["python", "-m", "gamelab.rl.train_unsloth", *args], cwd="/root/gamelab", check=True)
    finally:
        runs.commit()
        hf_cache.commit()


@app.local_entrypoint()
def main(model: str = "unsloth/Qwen3.5-9B", name: str = "qwen35-9b", tasks: str = "easy", sft_steps: int = 60,
         grpo_steps: int = 120, eval_n: int = 200, eval_every: int = 30, max_completion: int = 128):
    train.remote(["--model", model, "--out", f"/runs/{name}", "--tasks", tasks, "--sft-steps", str(sft_steps),
                  "--grpo-steps", str(grpo_steps), "--eval-n", str(eval_n), "--eval-every", str(eval_every),
                  "--max-completion", str(max_completion)])
    print(f"done: modal volume get gamelab-runs {name} ./runs/")
