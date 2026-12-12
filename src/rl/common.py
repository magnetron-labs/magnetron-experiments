import json
import resource
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, snapshot_download
from magnetron import DType, Tensor, context, device, nn, no_grad
from magnetron.snapshot import deserialize, serialize
from magnetron_models.models.qwen3.config import Qwen3Config
from magnetron_models.models.qwen3.model import Qwen3Model
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from tokenizers import Tokenizer

REPO = "Qwen/Qwen3-0.6B"
CKPT = Path("ckpt")
MAX_LEN = 1024
MAX_PROMPT = MAX_LEN - 640
TOOL_OUT_CHARS = 400
LOSS_CHUNK = 64
TRAIN_LAYERS = 12

console = Console(highlight=False)
gpu = "cuda:0" if context.is_device_available("cuda:0") else "cpu"
context.set_default_device(gpu)
context.set_default_dtype(DType.bf16)


def load_safetensors(file: Path) -> dict[str, Tensor]:
    raw = np.memmap(file, dtype=np.uint8, mode="r")
    n = int.from_bytes(raw[:8].tobytes(), "little")
    header, base, out = json.loads(raw[8 : 8 + n].tobytes()), 8 + n, {}
    for name, m in header.items():
        if name == "__metadata__":
            continue
        assert m["dtype"] == "BF16", m["dtype"]
        a, b = m["data_offsets"]
        u16 = np.frombuffer(raw[base + a : base + b], dtype=np.uint16)
        out[name.removeprefix("model.")] = Tensor(
            u16, dtype=DType.u16
        ).reinterpret_view(DType.bf16, *m["shape"])
    return out


def load_model(init: Path | None) -> tuple[Qwen3Model, Tokenizer]:
    root = Path(
        snapshot_download(
            REPO, allow_patterns=["config.json", "tokenizer.json", "model.safetensors"]
        )
    )
    cfg = Qwen3Config.decode(
        Qwen3Config, json.loads((root / "config.json").read_text()) | {"repo_id": REPO}
    )
    model = Qwen3Model(cfg, max_seq_len=MAX_LEN)
    with device("cpu"):
        weights = (
            deserialize(init)[0]
            if init
            else load_safetensors(root / "model.safetensors")
        )
        for name, p in model.named_parameters():
            p.data = weights.pop(name).cast(DType.bf16).transfer(gpu)
    model.embed_tokens.weight.requires_grad = False
    for layer in model.layers[
        : cfg.num_hidden_layers - TRAIN_LAYERS
    ]:  # freeze these blocks
        layer.requires_grad_(False)
    n = lambda ps: sum(p.numel for p in ps) / 1e6
    console.print(
        f"loaded [bold]{REPO}[/] from {init or 'HF'}: {n(model.parameters()):.0f}M params, [bold]{n(trainable(model)):.0f}M[/] trainable"
    )
    return model, Tokenizer.from_file(str(root / "tokenizer.json"))


def trainable(model: Qwen3Model) -> list[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


class AdamW32:
    def __init__(
        self,
        params: list[nn.Parameter],
        lr: float,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        self.params, self.lr, self.betas, self.eps, self.t = params, lr, betas, eps, 0
        with no_grad():
            self.state = [
                [
                    p.cast(DType.f32),
                    Tensor.zeros(*p.shape, dtype=DType.f32),
                    Tensor.zeros(*p.shape, dtype=DType.f32),
                ]
                for p in params
            ]

    def zero_grad(self) -> None:
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    @no_grad()
    def step(self) -> None:
        self.t += 1
        (b1, b2), lr = self.betas, self.lr
        for p, s in zip(self.params, self.state, strict=True):
            if p.grad is None:
                continue
            g = p.grad.cast(DType.f32)
            s[1] = b1 * s[1] + (1 - b1) * g
            s[2] = b2 * s[2] + (1 - b2) * g.sqr()
            s[0] = s[0] - lr * (s[1] / (1 - b1**self.t)) / (
                (s[2] / (1 - b2**self.t)).sqrt() + self.eps
            )
            p[...] = s[0].cast(DType.bf16)


def save_model(model: Qwen3Model, path: Path) -> None:
    path.parent.mkdir(exist_ok=True)
    serialize(
        path, {n: p.detach() for n, p in model.named_parameters()}, {"src_repo": REPO}
    )
    console.print(f"[dim]saved {path}[/]")


def init_path(default: Path | None) -> Path | None:
    return Path(sys.argv[1]) if len(sys.argv) > 1 else default


SYSTEM = (
    "You are a Python programmer. To execute code, put it in <run> tags and stop, for example:\n"
    '<run>\n```python\ndef add(a, b):\n    return a + b\nassert add(2, 3) == 5\nprint("ok")\n```\n</run>\n'
    "The output comes back in a tool message. Use this to test your function. "
    "When it works, give the final function in <answer> tags the same way: <answer>\n```python\n...\n```\n</answer>"
)
IM_END, EOT = "<|im_end|>", "<|endoftext|>"
ASSISTANT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def mbpp(split: str, tok: Tokenizer) -> list[dict]:
    f = hf_hub_download(
        "google-research-datasets/mbpp",
        f"full/{split}-00000-of-00001.parquet",
        repo_type="dataset",
    )
    tasks = [
        {
            "question": f"{r['text']}\nYour code should pass this test:\n{r['test_list'][0]}",
            "tests": r["test_list"],
            "setup": r["test_setup_code"],
            "ref": r["code"].replace("\r", ""),
        }
        for r in pq.read_table(f).to_pylist()
    ]
    return [t for t in tasks if len(Rollout(tok, t["question"]).ids) <= MAX_PROMPT]


def run_python(code: str, timeout: float = 5.0, cut: bool = True) -> str:
    sandbox = [
        "bwrap",
        "--ro-bind",
        "/",
        "/",
        "--tmpfs",
        "/tmp",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
    ]
    sandbox += [
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--chdir",
        "/tmp",
        sys.executable,
        "-I",
        "-c",
        code,
    ]
    limit = lambda: resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    try:
        p = subprocess.run(
            sandbox,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            preexec_fn=limit,
        )
        out = (p.stdout + p.stderr).strip() or "(no output)"
    except subprocess.TimeoutExpired:
        out = f"timeout after {timeout:.0f}s"
    return (
        out
        if not cut or len(out) <= TOOL_OUT_CHARS
        else out[:TOOL_OUT_CHARS] + "\n...(truncated)"
    )


def tool_msg(result: str) -> str:
    return f"<|im_start|>user\n<tool_response>\n{result}\n</tool_response>{IM_END}\n{ASSISTANT}"


class Rollout:
    def __init__(self, tok: Tokenizer, question: str) -> None:
        self.tok, self.ids, self.mask, self.text = tok, [], [], ""
        self.add(
            f"<|im_start|>system\n{SYSTEM}{IM_END}\n<|im_start|>user\n{question}{IM_END}\n{ASSISTANT}",
            learn=False,
        )

    def add(self, s: str | list[int], learn: bool) -> list[int]:
        ids = (
            self.tok.encode(s, add_special_tokens=False).ids
            if isinstance(s, str)
            else s
        )
        self.ids += ids
        self.mask += [learn] * len(ids)
        self.text += self.tok.decode(ids, skip_special_tokens=False)
        return ids

    def tensors(self) -> tuple[Tensor, Tensor]:
        return Tensor(self.ids, dtype=DType.i64), Tensor(self.mask, dtype=DType.bool)

    @property
    def n_learn(self) -> int:
        return sum(self.mask)


def logprob_sum(model: Qwen3Model, r: Rollout, scale: float | None = None) -> float:
    assert len(r.ids) <= MAX_LEN, (
        f"rollout of {len(r.ids)} tokens exceeds MAX_LEN={MAX_LEN} (rope cache size)"
    )
    ids, mask = r.tensors()
    pos = mask[1:].nonzero().reshape(-1)
    tgt = ids[1:].gather(0, pos)
    h = model.hidden(ids[:-1].reshape(1, -1), use_cache=False)
    hd = h.detach()
    hd.requires_grad = scale is not None
    total = 0.0
    for i in range(0, pos.shape[0], LOSS_CHUNK):
        p, y = (
            pos[i : i + LOSS_CHUNK].contiguous(),
            tgt[i : i + LOSS_CHUNK].contiguous(),
        )
        logits = model.head(hd, logits_at=p)[0].cast(DType.f32)
        z = logits - logits.amax(-1, True)
        lp = (
            z.gather(-1, y.unsqueeze(-1)).squeeze(-1) - z.exp().sum(dim=-1).log()
        ).sum()
        if scale is not None:
            (lp * scale).backward()
        total += lp.item()
    if scale is not None and h.requires_grad:
        (h * hd.grad).sum().backward()
    return total


def accumulate(model: Qwen3Model, rs: list[Rollout], weights: list[float]) -> None:
    n_tok = sum(r.n_learn for r in rs)
    for r, w in zip(rs, weights, strict=True):
        if w != 0.0:
            logprob_sum(model, r, scale=-w / n_tok)


def progress() -> Progress:
    cols = [
        SpinnerColumn(),
        TextColumn("[bold]{task.description:<8}"),
        BarColumn(bar_width=30),
        MofNCompleteColumn(),
    ]
    return Progress(
        *cols,
        TimeElapsedColumn(),
        TextColumn("eta"),
        TimeRemainingColumn(),
        TextColumn("{task.fields[info]}"),
        console=console,
    )


def show_config(title: str, model: Qwen3Model, rows: list[tuple[str, str]]) -> None:
    t = Table(
        title=title, show_header=False, title_justify="left", box=None, padding=(0, 2)
    )
    n = sum(p.numel for p in trainable(model)) / 1e6
    rows = [
        (
            "model",
            f"{REPO}, top {TRAIN_LAYERS}/28 blocks trained ({n:.0f}M params), bf16 + fp32 AdamW",
        ),
        ("device", gpu),
        *rows,
    ]
    for k, v in rows:
        t.add_row(f"[dim]{k}[/]", v)
    console.print(t)
