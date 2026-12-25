"""Reproduce the validation comparison and measure single-message CPU inference."""
import json
import os
import platform
import subprocess
import sys
from hashlib import file_digest, sha256
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from scripts.train_baseline import MODEL, SEED, git_state
from scripts.train_ensemble import CORPUS, OUT, TARGET, training_matrix
from scripts.tune_models import evaluate


def memory_mib():
    if sys.platform == "win32":
        import ctypes
        class Counters(ctypes.Structure):
            _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                        ("peak", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                        ("other", ctypes.c_size_t * 6)]
        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.byref(counters), ctypes.sizeof(counters)
        ):
            raise OSError("Cannot read working set")
        return counters.working_set / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def load_predictor(name, frame):
    models = {"baseline-v1": MODEL, "ensemble-v1": TARGET,
              "ensemble-v2": TARGET.with_name("ensemble-v2.joblib")}
    if name in models:
        return joblib.load(models[name]).predict
    if name == "linear-svm":
        vectorizer = joblib.load(MODEL).named_steps["tfidf"]
        features, labels = training_matrix(vectorizer)
        classifier = LinearSVC(C=1.0, random_state=SEED).fit(features, labels)
        return Pipeline([("tfidf", vectorizer), ("classifier", classifier)]).predict
    if name == "minilm":
        from scripts.compare_embeddings import BATCH_SIZE, CHUNK_SIZE, LIMIT, REVISION, embeddings, load_encoder
        with CORPUS.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        key = sha256(f"{digest}:{REVISION}:{LIMIT}:{BATCH_SIZE}:{CHUNK_SIZE}".encode()).hexdigest()
        cache = OUT / "minilm-cache" / key
        vectors = np.concatenate([np.load(cache / f"{i:06d}.npy", allow_pickle=False)
                                  for i in range(0, len(frame), CHUNK_SIZE)])
        if len(vectors) != len(frame):
            raise ValueError("Cached vectors do not match the corpus")
        train = frame.split.eq("train").to_numpy()
        classifier = LogisticRegression(C=2, max_iter=500, random_state=SEED)
        classifier.fit(vectors[train], frame.loc[train, "label"])
        session, tokenizer = load_encoder()
        return lambda texts: classifier.predict(embeddings(texts, session, tokenizer))
    raise ValueError(name)


def measure(name):
    frame = pd.read_parquet(CORPUS, columns=["split", "language", "label", "model_text"],
                            filters=[("split", "in", ["train", "validation"])])
    validation = frame[frame.split.eq("validation")]
    sample = validation[validation.model_text.str.len().le(500)].sample(n=100, random_state=SEED)
    with threadpool_limits(limits=1):
        predict = load_predictor(name, frame)
        initial = memory_mib()
        durations = []
        for value in sample.model_text:
            start = perf_counter()
            predict([value])
            durations.append((perf_counter() - start) * 1000)
        result = {"model": name, "first_ms": durations[0], "median_ms": np.median(durations[1:]),
                  "p95_ms": np.percentile(durations[1:], 95), "rss_mib": memory_mib(),
                  "rss_before_mib": initial}
    print(json.dumps(result))


def main():
    if len(sys.argv) > 1:
        measure(sys.argv[1])
        return
    rows = []
    for model in ["baseline-v1", "ensemble-v1", "ensemble-v2", "linear-svm", "minilm"]:
        result = subprocess.check_output([sys.executable, "-m", "scripts.benchmark_models", model],
                                         text=True, env={**os.environ, "TOKENIZERS_PARALLELISM": "false"})
        rows.append(json.loads(result))
        print(model, rows[-1]["p95_ms"], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "cpu_benchmark.csv", index=False, float_format="%.4f")
    with CORPUS.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    report = {"git": git_state(), "seed": SEED, "device": platform.processor(), "data_sha256": digest,
              "sample": "100 validation messages up to 500 characters", "timing": "first + 99 repeats",
              "memory": "process working set on Windows, peak RSS on Unix", "results": rows}
    (OUT / "cpu_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
