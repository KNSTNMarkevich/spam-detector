"""Evaluate frozen MiniLM representations with a linear classifier."""
from hashlib import file_digest, sha256
import json
from time import perf_counter

import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

from scripts.fetch_encoder import ENCODER, FILES, MODEL_ID, REVISION
from scripts.train_baseline import SEED, git_state, metrics
from scripts.train_ensemble import CORPUS, OUT


LIMIT = 128
DIMENSIONS = 384
BATCH_SIZE = 16
CHUNK_SIZE = 512


def load_encoder():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(ENCODER / "model_quint8_avx2.onnx"),
                                   sess_options=options, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(ENCODER / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=LIMIT)
    tokenizer.no_padding()
    return session, tokenizer


def embeddings(texts, session, tokenizer):
    encoded = tokenizer.encode_batch(texts)
    output = np.empty((len(encoded), DIMENSIONS), dtype=np.float32)
    order = sorted(range(len(encoded)), key=lambda index: len(encoded[index].ids))
    for offset in range(0, len(order), BATCH_SIZE):
        indexes = order[offset:offset + BATCH_SIZE]
        batch = [encoded[index] for index in indexes]
        length = max(len(item.ids) for item in batch)
        ids = np.full((len(batch), length), tokenizer.token_to_id("<pad>"), dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, item in enumerate(batch):
            ids[i, :len(item.ids)] = item.ids
            mask[i, :len(item.ids)] = 1
        states = session.run(["last_hidden_state"], {
            "input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)
        })[0]
        output[indexes] = (states * mask[:, :, None].astype(np.float32)).sum(axis=1) / mask.sum(axis=1)[:, None]
    return normalize(output)


def extract(frame, cache):
    session, tokenizer = load_encoder()
    vectors = np.empty((len(frame), DIMENSIONS), dtype=np.float32)
    start = perf_counter()
    for offset in range(0, len(frame), CHUNK_SIZE):
        chunk = frame.iloc[offset:offset + CHUNK_SIZE]
        path = cache / f"{offset:06d}.npy"
        if path.exists():
            values = np.load(path, allow_pickle=False)
        else:
            values = embeddings(chunk.model_text.tolist(), session, tokenizer)
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.save(stream, values, allow_pickle=False)
            temporary.replace(path)
        if values.shape != (len(chunk), DIMENSIONS) or not np.isfinite(values).all():
            raise ValueError(f"Incorrect vectors in {path}")
        vectors[offset:offset + len(chunk)] = values
        if offset % (10 * CHUNK_SIZE) == 0 or offset + len(chunk) == len(frame):
            print(f"{offset+len(chunk)}/{len(frame)} messages, {perf_counter()-start:.1f} s", flush=True)
    return vectors


def main():
    with CORPUS.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    key = sha256(f"{digest}:{REVISION}:{LIMIT}:{BATCH_SIZE}:{CHUNK_SIZE}".encode()).hexdigest()
    cache = OUT / "minilm-cache" / key
    cache.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(CORPUS, columns=["split", "language", "label", "model_text"],
                            filters=[("split", "in", ["train", "validation"])])
    start = perf_counter()
    vectors = extract(frame, cache)
    extract_seconds = perf_counter() - start
    train = frame.split.eq("train").to_numpy()
    validation = frame.loc[~train]
    with threadpool_limits(limits=1):
        classifier = LogisticRegression(C=2, max_iter=500, random_state=SEED)
        start = perf_counter()
        classifier.fit(vectors[train], frame.loc[train, "label"])
        fit_seconds = perf_counter() - start
        predicted = classifier.predict(vectors[~train])
    results = {}
    summary = []
    for lang in ("all", "ru", "en"):
        mask = validation.language.eq(lang) if lang != "all" else np.ones(len(validation), bool)
        actual = validation.loc[mask, "label"]
        report = metrics(actual, predicted[mask])
        results[lang] = report
        scam = report["classes"]["scam"]
        summary.append({"language": lang, "accuracy": report["accuracy"],
                        "f1_macro": report["macro"]["f1-score"],
                        "scam_found": round(scam["recall"] * scam["support"]),
                        "scam_total": int(scam["support"]),
                        "safe_false_alarms": int(((actual == "safe") & (predicted[mask] != "safe")).sum())})
    table = pd.DataFrame(summary)
    table.to_csv(OUT / "minilm_validation.csv", index=False, float_format="%.6f")
    log = {"git": git_state(), "seed": SEED, "data_sha256": digest, "model": MODEL_ID,
           "revision": REVISION, "license": "Apache-2.0", "files": FILES,
           "runtime": ort.__version__, "device": "CPU", "max_tokens": LIMIT,
           "dimensions": DIMENSIONS, "batch_size": BATCH_SIZE, "train_rows": int(train.sum()),
           "validation_rows": len(validation), "pooling": "masked mean + L2",
           "classifier": classifier.get_params(), "extract_seconds_this_run": round(extract_seconds, 2),
           "fit_seconds": round(fit_seconds, 2), "validation": results}
    (OUT / "minilm_validation.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(table.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
