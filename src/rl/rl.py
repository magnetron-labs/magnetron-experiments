import random
import re
import time

from common import (
    ASSISTANT,
    CKPT,
    EOT,
    IM_END,
    MAX_LEN,
    AdamW32,
    Rollout,
    accumulate,
    console,
    init_path,
    load_model,
    mbpp,
    progress,
    run_python,
    save_model,
    show_config,
    tool_msg,
    trainable,
)
from magnetron import DType, Tensor, no_grad
from magnetron_models.models.qwen3.model import Qwen3Model
from rich.panel import Panel
from rich.progress import Progress
from rich.text import Text
from tokenizers import Tokenizer

MAX_TURNS = 3
MAX_TURN_TOKS = 320
RL_STEPS, RL_PROMPTS, RL_GROUP, RL_LR, RL_TEMP = 200, 4, 8, 2e-6, 1.0
TOP_K = 256
EVAL_EVERY, EVAL_N = 20, 32
STOPS = ("</run>", "</answer>")


def extract_code(s: str) -> str:
    return re.sub(r"^\s*```[a-z]*\n|```\s*$", "", s).strip()


def reward(text: str, task: dict) -> float:
    m = re.search(r"<answer>(.*?)(?:</answer>|<\|im_end\|>|$)", text, re.S)
    if m is None:
        return 0.0
    checks = "".join(
        f"try:\n    {t}\n    _ok += 1\nexcept BaseException:\n    pass\n"
        for t in task["tests"]
    )
    nonce = random.getrandbits(64)
    out = run_python(
        f'{task["setup"]}\n{extract_code(m.group(1))}\n_ok = 0\n{checks}print("PASSED-{nonce}", _ok)',
        cut=False,
    )
    n = re.search(rf"PASSED-{nonce} (\d+)", out)
    return int(n.group(1)) / len(task["tests"]) if n else 0.0


def sample(logits: Tensor, temp: float) -> int:
    logits = logits.cast(DType.f32)
    if temp <= 0:
        return int(logits.argmax(dim=0).item())
    vals, idx = (logits / temp).topk(TOP_K, dim=0, largest=True, sorted=False)
    return int(
        idx.gather(
            0, vals.softmax(dim=-1).reshape(1, -1).multinomial(num_samples=1).reshape(1)
        ).item()
    )


@no_grad()
def rollout(
    model: Qwen3Model, tok: Tokenizer, task: dict, temp: float
) -> tuple[Rollout, float]:
    stop_ids = {tok.token_to_id(IM_END), tok.token_to_id(EOT)}
    r = Rollout(tok, task["question"])
    model.reset_state()
    pending = r.ids
    for _ in range(MAX_TURNS):
        turn, text = [], ""
        while len(turn) < MAX_TURN_TOKS and len(r.ids) + len(turn) < MAX_LEN - 48:
            t = sample(model(Tensor([pending], dtype=DType.i64))[0, -1], temp)
            turn.append(t)
            pending = [t]
            text = tok.decode(turn)
            if t in stop_ids or any(s in text[-12:] for s in STOPS):
                break
        if not turn:
            break
        r.add(turn, learn=True)
        call = re.search(r"<run>(.*?)</run>", text, re.S)
        if "<answer>" in text or call is None or len(r.ids) >= MAX_LEN - 160:
            break
        env = ("\n" if turn[-1] in stop_ids else f"{IM_END}\n") + tool_msg(
            run_python(extract_code(call.group(1)))
        )
        env = tok.encode(env, add_special_tokens=False).ids
        if len(r.ids) + len(env) >= MAX_LEN - 64:
            break
        pending = [pending[-1], *r.add(env, learn=False)]
    return r, reward(text, task)


def evaluate(
    model: Qwen3Model, tok: Tokenizer, tasks: list[dict], prog: Progress
) -> float:
    bar, total = prog.add_task("eval", total=len(tasks), info=""), 0.0
    for t in tasks:
        total += rollout(model, tok, t, temp=0.0)[1]
        prog.advance(bar)
    prog.remove_task(bar)
    return total / len(tasks)


def color(x: float) -> str:
    return "green" if x >= 0.5 else "yellow" if x >= 0.25 else "red"


def show_sample(r: Rollout, rew: float, step: int) -> None:
    text = r.text.split(ASSISTANT, 1)[1].replace(ASSISTANT, "\n").strip()
    console.print(
        Panel(
            Text(text[:2500]),
            title=f"sample · step {step} · reward {rew:.2f}",
            border_style="cyan",
            title_align="left",
        )
    )


def rl(model: Qwen3Model, tok: Tokenizer) -> None:
    opt, rng = AdamW32(trainable(model), lr=RL_LR), random.Random(0)
    train, test = (
        mbpp("train", tok),
        random.Random(1234).sample(mbpp("test", tok), EVAL_N),
    )
    history: list[float] = []
    with progress() as prog:
        bar = prog.add_task("rl", total=RL_STEPS, info="")
        for step in range(RL_STEPS + 1):
            if step % EVAL_EVERY == 0 or step == RL_STEPS:
                acc = evaluate(model, tok, test, prog)
                console.rule(
                    f"[bold {color(acc)}]eval · step {step} · greedy pass rate on {EVAL_N} MBPP test problems: {acc:.3f}"
                )
                if step:
                    save_model(model, CKPT / "rl.mag")
            if step == RL_STEPS:
                break
            t0, rs, rewards = time.perf_counter(), [], []
            roll = prog.add_task("rollouts", total=RL_PROMPTS * RL_GROUP, info="")
            for task in rng.sample(train, RL_PROMPTS):
                for _ in range(RL_GROUP):
                    r, rew = rollout(model, tok, task, RL_TEMP)
                    rs.append(r)
                    rewards.append(rew)
                    prog.advance(roll)
            prog.remove_task(roll)
            R = Tensor(rewards, dtype=DType.f32).reshape(RL_PROMPTS, RL_GROUP)
            advs = (R - R.mean(dim=1, keepdim=True)).reshape(-1).tolist()
            rew, solved = (
                R.mean().item(),
                int(R.eq(1.0).any(dim=1).cast(DType.i64).sum().item()),
            )
            t1 = time.perf_counter()
            opt.zero_grad()
            accumulate(model, rs, advs)
            opt.step()
            history.append(rew)
            avg = sum(history[-10:]) / len(history[-10:])
            n_tok = sum(r.n_learn for r in rs) / len(rs)
            calls = sum(r.text.count("<tool_response>") for r in rs) / len(rs)
            console.print(
                f"[dim]step[/] {step:3d}  reward [bold {color(rew)}]{rew:.3f}[/]  avg10 [{color(avg)}]{avg:.3f}[/]  "
                f"solved {solved}/{RL_PROMPTS}  toks {n_tok:4.0f}  tool calls {calls:.2f}  [dim]{t1 - t0:.0f}s + {time.perf_counter() - t1:.0f}s[/]"
            )
            prog.update(bar, advance=1, info=f"avg10 {avg:.3f}")
            if step % 10 == 0:
                show_sample(rs[0], rewards[0], step)


if __name__ == "__main__":
    sft_ckpt = CKPT / "sft.mag"
    model, tok = load_model(init_path(sft_ckpt if sft_ckpt.exists() else None))
    rows = [
        (
            "steps",
            f"{RL_STEPS} x {RL_PROMPTS} problems x {RL_GROUP} samples, lr {RL_LR}, temp {RL_TEMP}, top-k {TOP_K}",
        )
    ]
    rows += [
        ("rollout", f"{MAX_TURNS} turns, {MAX_TURN_TOKS} tokens/turn, {MAX_LEN} max"),
        ("eval", f"every {EVAL_EVERY} steps, {EVAL_N} problems"),
    ]
    show_config("rl.py", model, rows)
    rl(model, tok)
