"""Simulate-and-revise loop: the model writes an edit, the simulator plays the edited game, the model sees the result
and may revise. Shared by the hosted demo (modal_serve.py) and the multi-turn eval.

Each revision replaces the previous edit and is applied to the original game, so the final answer is one edit,
scored by the same checker as single-shot answers.
"""
from .. import engines
from . import edits, hard_tasks, tasks
from .prompt import SYSTEM

FEEDBACK = ("Simulator, {seeds} fights with your edit applied: {outcomes}. Average fight {secs:.0f} s.\n"
            "If the request is met, reply with the same edit lines. Otherwise reply with corrected edit lines for the "
            "original file; they replace your previous edit.")


def first_messages(game_yaml: str, request: str):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Game file:\n{game_yaml}\nRequest: {request}"}]


def simulate(game: dict, edit: str):
    """(feedback text, stats) for an edit, or (error text, None) when it doesn't apply or validate."""
    try:
        new = edits.apply(game, tasks.clean(edit))
    except edits.EditError as e:
        return f"Your edit could not be applied: {e}. Reply with corrected edit lines for the original file.", None
    rep = engines.validate(new)
    if not rep.ok:
        return f"Your edit made the game invalid: {rep.errors[0]}. Reply with corrected edit lines for the original file.", None
    counts, secs = hard_tasks.sim_stats(new)
    outcomes = ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
    stats = {"outcomes": dict(counts), "avg_seconds": round(secs, 1), "seeds": hard_tasks.SEEDS}
    return FEEDBACK.format(seeds=hard_tasks.SEEDS, outcomes=outcomes, secs=secs), stats


def run(generate, game: dict, game_yaml: str, request: str, turns: int = 3):
    """generate(list of message lists) -> list of texts. Returns the trace; the last turn's edit is the answer."""
    msgs = first_messages(game_yaml, request)
    trace = []
    for i in range(turns):
        edit = tasks.clean(generate([msgs])[0])
        feedback, stats = simulate(game, edit)
        trace.append({"turn": i, "edit": edit, "stats": stats})
        if i and edit == trace[-2]["edit"]:  # the model kept its answer: done
            break
        msgs = msgs + [{"role": "assistant", "content": edit}, {"role": "user", "content": feedback}]
    return trace
