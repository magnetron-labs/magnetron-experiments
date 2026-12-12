import time
import os
from pathlib import Path
from magnetron import Tensor, DType, nn, optim, no_grad, context, sync
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    MofNCompleteColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

import matplotlib
from matplotlib import pyplot as plt

os.environ["MAG_LOG_LEVEL"] = "debug"

if context.is_device_available("cuda:0"):
    context.set_default_device("cuda:0")
context.set_default_dtype(DType.bf16)

batch_size = 32
seq_len = 256
epochs = 5000
eval_interval = 500  # eval N steps
eval_batches = 50  # batch avg per split for loss estimate
n_emb = 384
n_layers = 6
n_heads = 6
lr = 3e-4
dropout_p = 0.2
eval_sample_toks = 0  # tokens streamed at each eval
final_sample_toks = 1000  # tokens streamed after training

DATA_DIR = Path("/home/mario/Desktop/magnetron-sdr-radio-transcriber/transcription")


def read_text_file(path: Path) -> str | None:
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if b"\0" in raw[:8192]:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def load_dataset_corpus(root: Path) -> str:
    parts: list[str] = []
    n_files = n_skipped = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            content = read_text_file(Path(dirpath) / name)
            if content is None:
                n_skipped += 1
                continue
            parts.append(content if content.endswith("\n") else content + "\n")
            n_files += 1
    text = "".join(parts)
    print(f"Dataset loaded {n_files} txt files from dir: {root}: {len(text):,} chars")
    return text


text = load_dataset_corpus(DATA_DIR)

chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"Vocab Size: {vocab_size}")

stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])

device = context.get_default_device()

data = Tensor(encode(text), dtype=DType.i64, device="cpu")
del text
n = int(data.numel * 0.9)
train_data = data[:n]
val_data = data[n:]


def batch(split: str) -> tuple[Tensor, Tensor]:
    assert split in ("train", "val")
    dat = train_data if split == "train" else val_data
    ix = Tensor.uniform(
        (batch_size,), low=0, high=len(dat) - seq_len, dtype=DType.i64, device="cpu"
    ).tolist()
    x = Tensor.stack([dat[i : i + seq_len] for i in ix])
    y = Tensor.stack([dat[i + 1 : i + seq_len + 1] for i in ix])
    return x.transfer(device), y.transfer(device)


class MHA(nn.Module):
    def __init__(self, num_heads: int, head_size: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.qkv = nn.Linear(n_emb, 3 * num_heads * head_size, bias=False)
        self.register_buffer("tril", Tensor.ones(seq_len, seq_len).tril())
        self.proj = nn.Linear(num_heads * head_size, n_emb)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x: Tensor) -> Tensor:
        B, T, C = x.shape
        H, hs = self.num_heads, self.head_size
        q, k, v = self.qkv(x).split(H * hs, dim=-1)
        q = q.view(B, T, H, hs).transpose(1, 2)
        k = k.view(B, T, H, hs).transpose(1, 2)
        v = v.view(B, T, H, hs).transpose(1, 2)
        w = q @ k.transpose(-2, -1) * hs**-0.5
        w = w.masked_fill(self.tril[:T, :T] == 0, float("-inf")).softmax(dim=-1)
        o = (w @ v).transpose(1, 2).reshape(B, T, H * hs)
        return self.dropout(self.proj(o))


class LM(nn.Module):
    class _Block(nn.Module):
        def __init__(self, n_heads: int) -> None:
            super().__init__()
            head_size = n_emb // n_heads
            self.attn = MHA(n_heads, head_size)
            self.ffn = nn.Sequential(
                nn.Linear(n_emb, 4 * n_emb),
                nn.ReLU(),
                nn.Linear(4 * n_emb, n_emb),
                nn.LayerNorm(n_emb),
                nn.Dropout(dropout_p),
            )
            self.ln1 = nn.LayerNorm(n_emb)
            self.ln2 = nn.LayerNorm(n_emb)

        def forward(self, x: Tensor) -> Tensor:
            x = x + self.attn(self.ln1(x))
            x = x + self.ffn(self.ln2(x))
            return x

    def __init__(self) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_emb)
        self.pos_emb = nn.Embedding(seq_len, n_emb)
        self.blocks = nn.Sequential([self._Block(n_heads) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(n_emb)
        self.lm_head = nn.Linear(n_emb, vocab_size)

    def forward(
        self, idx: Tensor, targets: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        B, T = idx.shape
        tok_emb = self.tok_emb(idx)
        pos_emb = self.pos_emb(Tensor.arange(T))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln(x)
        logits = self.lm_head(x)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = nn.CrossEntropyLoss()(logits, targets)
        return logits, loss

    @no_grad()
    def gen(self, idx: Tensor, max_toks: int, stream: bool = False) -> Tensor:
        for _ in range(max_toks):
            logits, loss = self(idx[:, -seq_len:])
            logits = logits[:, -1, :]
            probs = logits.softmax(dim=-1)
            idx_next = probs.multinomial(num_samples=1)
            idx = Tensor.cat([idx, idx_next], dim=1)
            if stream:
                print(itos[idx_next.tolist()[0][0]], end="", flush=True)
        if stream:
            print(flush=True)
        return idx


model = LM()
print(model)
optim = optim.AdamW(model.parameters(), lr=lr)


@no_grad()
def estimate_loss() -> dict[str, float]:
    out = {}
    model.eval()
    for split in ("train", "val"):
        losses = []
        for _ in range(eval_batches):
            x, y = batch(split)
            _, loss = model(x, y)
            losses.append(loss)
        out[split] = Tensor.stack(losses).mean().item()
    model.train()
    return out


def sample(max_toks: int) -> None:
    if max_toks == 0:
        return
    model.eval()
    ctx = Tensor.full((1, 1), fill_value=stoi.get("\n", 0), dtype=DType.i64)
    model.gen(ctx, max_toks=max_toks, stream=True)
    model.train()


train_losses: list[float] = []
val_losses: list[float] = []

tokens_per_step = batch_size * seq_len
train_time = 0.0
t_start = time.perf_counter()

progress = Progress(
    SpinnerColumn(),
    TextColumn("[bold blue]Training"),
    BarColumn(),
    MofNCompleteColumn(),
    TextColumn("•"),
    TimeElapsedColumn(),
    TextColumn("<"),
    TimeRemainingColumn(),
    TextColumn("• {task.fields[status]}"),
)

with progress:
    task = progress.add_task("train", total=epochs, status="")
    for step in range(epochs):
        if step % eval_interval == 0:
            sync()
            t_eval = time.perf_counter()
            losses = estimate_loss()
            eval_s = time.perf_counter() - t_eval
            tl = losses["train"]
            tv = losses["val"]
            msg = f"Step {step}: train loss = {tl:.4f}, val loss = {tv:.4f}, eval {eval_s:.1f}s"
            status = f"train {tl:.4f} • val {tv:.4f}"
            if step > 0:
                step_s = train_time / eval_interval
                eta_s = (epochs - step) * step_s + (
                    epochs - step
                ) / eval_interval * eval_s
                msg += f", {step_s * 1e3:.0f} ms/step, {tokens_per_step / step_s:,.0f} tok/s, ETA {eta_s / 60:.1f} min"
                status += f" • {tokens_per_step / step_s:,.0f} tok/s"
            progress.console.print(msg)
            progress.update(task, status=status)
            if step > 0 and eval_sample_toks > 0:
                progress.console.print("-" * 20 + " sample " + "-" * 20)
                sample(eval_sample_toks)
                progress.console.print("-" * 48)
            train_losses.append(tl)
            val_losses.append(tv)
            train_time = 0.0
        t_step = time.perf_counter()
        xb, yb = batch("train")
        logits, loss = model(xb, yb)
        optim.zero_grad()
        loss.backward()
        optim.step()
        if (step + 1) % eval_interval == 0:
            sync()
        train_time += time.perf_counter() - t_step
        progress.advance(task)

print(f"Training done in {(time.perf_counter() - t_start) / 60:.1f} min")

sample(final_sample_toks)

fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
ax.plot(
    range(0, len(train_losses) * eval_interval, eval_interval),
    train_losses,
    label="Train",
)
ax.plot(
    range(0, len(train_losses) * eval_interval, eval_interval),
    val_losses,
    label="Validation",
)
ax.set(xlabel="Training step", ylabel="Cross-entropy loss")
ax.grid(alpha=0.25)
ax.legend(frameon=False)
