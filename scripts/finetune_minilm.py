"""Adapt the final four MiniLM layers and a classification head on the local corpus."""

import argparse
from hashlib import file_digest
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from tokenizers import Tokenizer
from safetensors.torch import load_file

from scripts.fetch_encoder import ENCODER, MODEL_ID, REVISION, TRAINING_FILES
from scripts.train_baseline import CLASSES, OUT, PROCESSED, SEED, git_state, metrics


CORPUS = PROCESSED / "reviewed.parquet"
CHECKPOINT = ENCODER / "finetuned-v1.pt"
MAX_TOKENS = 128
UNFROZEN_LAYERS = 4
LR = 2e-5
HEAD_LR = 1e-4


class MiniLMEncoder(nn.Module):
    """Recreate the BERT encoder using native PyTorch layers and the pinned weights."""
    def __init__(self):
        super().__init__()
        config = json.loads((ENCODER / "config.json").read_text())
        weights = load_file(str(ENCODER / "model.safetensors"))
        size = config["hidden_size"]
        eps = config["layer_norm_eps"]
        self.word = nn.Embedding.from_pretrained(weights["embeddings.word_embeddings.weight"])
        self.position = nn.Embedding.from_pretrained(weights["embeddings.position_embeddings.weight"])
        self.token_type = nn.Embedding.from_pretrained(weights["embeddings.token_type_embeddings.weight"])
        self.norm = nn.LayerNorm(size, eps=eps)
        self.norm.load_state_dict({k: weights["embeddings.LayerNorm."+k] for k in ("bias", "weight")})
        self.dropout = nn.Dropout(config["hidden_dropout_prob"])
        self.layers = nn.ModuleList()
        for i in range(config["num_hidden_layers"]):
            layer = nn.TransformerEncoderLayer(
                d_model=size, nhead=config["num_attention_heads"], dim_feedforward=config["intermediate_size"],
                dropout=config["hidden_dropout_prob"], activation="gelu", layer_norm_eps=eps,
                batch_first=True, norm_first=False,
            )
            # BERT applies dropout after the second projection, not between projections.
            layer.dropout = nn.Identity()
            prefix = f"encoder.layer.{i}."
            state = {}
            for key in ["weight", "bias"]:
                state["self_attn.in_proj_" + key] = torch.cat([
                    weights[prefix + "attention.self." + name + "." + key]
                    for name in ("query", "key", "value")
                ])
                for dest, source in [
                    ("self_attn.out_proj", "attention.output.dense"),
                    ("norm1", "attention.output.LayerNorm"), ("linear1", "intermediate.dense"),
                    ("linear2", "output.dense"), ("norm2", "output.LayerNorm"),
                ]:
                    state[dest + "." + key] = weights[prefix + source + "." + key]
            layer.load_state_dict(state, strict=True)
            self.layers.append(layer)

    def forward(self, ids, mask):
        positions = torch.arange(ids.shape[1], device=ids.device)
        hidden = self.dropout(self.norm(self.word(ids) + self.position(positions) + self.token_type.weight[0]))
        for layer in self.layers:
            hidden = layer(hidden, src_key_padding_mask=~mask.bool())
        return hidden


class MiniLMClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = MiniLMEncoder()
        self.encoder.requires_grad_(False)
        for layer in self.encoder.layers[-UNFROZEN_LAYERS:]:
            layer.requires_grad_(True)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(self.encoder.word.embedding_dim, len(CLASSES)))

    def forward(self, ids, mask):
        states = self.encoder(ids, mask)
        pooled = (states * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        return self.head(pooled)


def build_batch(tokenizer, texts, labels, device="cuda"):
    encoded = tokenizer.encode_batch(texts)
    ids = torch.tensor([item.ids for item in encoded], device=device)
    mask = torch.tensor([item.attention_mask for item in encoded], device=device)
    targets = torch.tensor([CLASSES.index(label) for label in labels], device=device)
    return ids, mask, targets


def evaluate(model, tokenizer, frame, batch_size):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(frame), batch_size):
            batch = frame.iloc[start:start + batch_size]
            ids, mask, _ = build_batch(tokenizer, batch.model_text.tolist(), batch.label.tolist())
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(ids, mask)
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    predicted = np.asarray(CLASSES)[predictions]
    results = {}
    for language in ("all", "ru", "en"):
        mask = frame.language.eq(language) if language != "all" else np.ones(len(frame), dtype=bool)
        actual = frame.loc[mask, "label"]
        report = metrics(actual, predicted[mask])
        report["safe_false_alarms"] = int(((actual == "safe") & (predicted[mask] != "safe")).sum())
        results[language] = report
    return results


def load_tokenizer():
    tokenizer = Tokenizer.from_file(str(ENCODER / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=MAX_TOKENS)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>", pad_to_multiple_of=8)
    return tokenizer


def verify_checkpoint():
    from scripts.benchmark_models import memory_mib

    log = json.loads((OUT / "finetune_minilm.json").read_text(encoding="utf-8"))
    with CORPUS.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != log["data_sha256"]:
            raise ValueError("Corpus changed")
    model = MiniLMClassifier()
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if set(state) != {name for name, value in model.named_parameters() if value.requires_grad}:
        raise ValueError("Incomplete checkpoint")
    model.load_state_dict(state, strict=False)
    tokenizer = load_tokenizer()
    valid = pd.read_parquet(CORPUS, columns=["model_text", "language", "label"],
                            filters=[("split", "==", "validation")])
    model.cuda()
    actual = evaluate(model, tokenizer, valid, log["batch_size"])
    expected = log["epochs"][log["best_epoch"]-1]["validation"]
    if actual != expected:
        raise ValueError("Restored validation metrics differ from the selected epoch")
    print("Checkpoint verified on validation", flush=True)
    model.cpu().eval()
    torch.set_num_threads(4)
    sample = valid[valid.model_text.str.len().le(500)].sample(n=100, random_state=SEED)
    durations = []
    initial = memory_mib()
    with torch.inference_mode():
        for value in sample.model_text:
            start = perf_counter()
            ids, mask, _ = build_batch(tokenizer, [value], [CLASSES[0]], device="cpu")
            model(ids, mask).argmax(dim=1).item()
            durations.append((perf_counter() - start) * 1000)
    result = {"model": "minilm-finetuned", "first_ms": durations[0], "median_ms": np.median(durations[1:]),
              "p95_ms": np.percentile(durations[1:], 95), "rss_mib": memory_mib(), "rss_before_mib": initial}
    (OUT / "finetuned_cpu.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)


def run(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The training profile requires CUDA with BF16 support")
    if CHECKPOINT.exists() and not args.smoke:
        raise FileExistsError(f"Existing checkpoint: {CHECKPOINT}")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    tokenizer = load_tokenizer()
    frame = pd.read_parquet(CORPUS, columns=["split", "language", "model_text", "label"],
                            filters=[("split", "in", ["train", "validation"])])
    train = frame[frame.split.eq("train")]
    validation = frame[frame.split.eq("validation")]
    if args.smoke:
        train = train.sample(n=args.batch_size * 4, random_state=SEED)
    model = MiniLMClassifier().cuda()
    params = [p for p in model.encoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": params, "lr": LR},
                                   {"params": model.head.parameters(), "lr": HEAD_LR}], weight_decay=0.01)
    steps = (len(train) + args.batch_size - 1) // args.batch_size
    epochs = 1 if args.smoke else args.epochs
    total_steps = steps * epochs
    warmup = int(total_steps * 0.1)
    def lr_multiplier(step):
        if step < warmup:
            return step / warmup
        return max(0.0, (total_steps - step) / (total_steps - warmup))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    with CORPUS.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    log = {
        "git": git_state(), "seed": SEED, "device": torch.cuda.get_device_name(),
        "torch": torch.__version__, "data_sha256": digest, "revision": REVISION,
        "model": MODEL_ID, "files": TRAINING_FILES, "train_rows": len(train),
        "validation_rows": 0 if args.smoke else len(validation), "batch_size": args.batch_size,
        "max_tokens": MAX_TOKENS, "unfrozen_layers": UNFROZEN_LAYERS, "lr": LR,
        "head_lr": HEAD_LR, "weight_decay": 0.01, "precision": "bf16",
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "epochs": [],
    }
    print(f"{log['device']} | {log['trainable_parameters']} trainable parameters", flush=True)
    best = -1
    output = OUT / ("finetune_smoke.json" if args.smoke else "finetune_minilm.json")
    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = train.sample(frac=1, random_state=SEED + epoch)
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        total_loss = 0.0
        for step, offset in enumerate(range(0, len(train), args.batch_size), start=1):
            batch = shuffled.iloc[offset:offset + args.batch_size]
            ids, mask, targets = build_batch(tokenizer, batch.model_text.tolist(), batch.label.tolist())
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = nn.functional.cross_entropy(model(ids, mask), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(batch)
            if step in (10, 100) or step % 500 == 0:
                print(f"epoch {epoch} | {step}/{steps} | loss={total_loss/(offset+len(batch)):.4f}", flush=True)
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        result = {"epoch": epoch, "train_loss": total_loss / len(train), "seconds": seconds,
                  "messages_per_second": len(train) / seconds,
                  "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}
        if not args.smoke:
            result["validation"] = evaluate(model, tokenizer, validation, args.batch_size)
            score = result["validation"]["all"]["macro"]["f1-score"]
            if score > best:
                best = score
                log["best_epoch"] = epoch
                log["checkpoint"] = str(CHECKPOINT.relative_to(ENCODER.parent.parent))
                checkpoint = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
                torch.save(checkpoint, CHECKPOINT)
            print(f"epoch {epoch} | validation F1-macro={score:.4f}", flush=True)
        log["epochs"].append(result)
        output.write_text(json.dumps(log, indent=2), encoding="utf-8")
        print(f"epoch {epoch} | {seconds:.1f} s | {result['messages_per_second']:.1f} msg/s | "
              f"peak {result['peak_allocated_mib']:.0f} MiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.verify:
        verify_checkpoint()
    else:
        run(args)
