import random

from common import (
    CKPT,
    IM_END,
    AdamW32,
    Rollout,
    accumulate,
    console,
    init_path,
    load_model,
    logprob_sum,
    mbpp,
    progress,
    run_python,
    save_model,
    show_config,
    tool_msg,
    trainable,
)
from magnetron import no_grad
from magnetron_models.models.qwen3.model import Qwen3Model
from tokenizers import Tokenizer

SFT_STEPS, SFT_BATCH, SFT_LR = 30, 8, 1e-5


def demo(tok: Tokenizer, task: dict) -> Rollout:
    r, code = Rollout(tok, task["question"]), task["ref"].strip()
    test = f'{task["setup"]}\n{code}\n{task["tests"][0]}\nprint("ok")'.strip()
    r.add(f"<run>\n```python\n{test}\n```\n</run>", learn=True)
    r.add(f"{IM_END}\n" + tool_msg(run_python(test)), learn=False)
    r.add(f"<answer>\n```python\n{code}\n```\n</answer>{IM_END}", learn=True)
    return r


def sft(model: Qwen3Model, tok: Tokenizer) -> None:
    opt, rng, tasks = (
        AdamW32(trainable(model), lr=SFT_LR),
        random.Random(0),
        mbpp("validation", tok),
    )
    with progress() as prog:
        bar = prog.add_task("sft", total=SFT_STEPS, info="")
        for step in range(SFT_STEPS):
            batch = [demo(tok, t) for t in rng.sample(tasks, SFT_BATCH)]
            opt.zero_grad()
            accumulate(model, batch, [1.0] * len(batch))
            opt.step()
            with no_grad():
                nll = -sum(logprob_sum(model, r) for r in batch[:2]) / sum(
                    r.n_learn for r in batch[:2]
                )
            console.print(f"[dim]step[/] {step:3d}  nll/tok [bold]{nll:.4f}[/]")
            prog.update(bar, advance=1, info=f"nll {nll:.3f}")
    save_model(model, CKPT / "sft.mag")


if __name__ == "__main__":
    model, tok = load_model(init_path(None))
    show_config(
        "sft.py", model, [("steps", f"{SFT_STEPS} x {SFT_BATCH} demos, lr {SFT_LR}")]
    )
    sft(model, tok)
