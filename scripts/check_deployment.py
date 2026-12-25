"""Verify the running local API on controlled examples and measure response times."""
from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

import numpy as np
import pandas as pd
import requests

from scripts.train_baseline import CONTROLS, SEED
from scripts.train_ensemble import CORPUS, OUT


URL = "http://127.0.0.1:8000"


def predict(text):
    start = perf_counter()
    response = requests.post(URL + "/predict", json={"text": text}, timeout=10)
    elapsed = (perf_counter() - start) * 1000
    response.raise_for_status()
    result = response.json()
    return result["label"], result["uncertain"], elapsed


def main():
    health = requests.get(URL + "/health", timeout=5).json()
    assert health == {"ready": True, "model_version": "ensemble-v2"}
    assert requests.get("http://127.0.0.1:8501/_stcore/health", timeout=5).ok
    for text in ["", "  ", "x" * 5001, 123]:
        assert requests.post(URL + "/predict", json={"text": text}, timeout=5).status_code == 422
    for text in CONTROLS:
        predict(text)
    assert predict("Подтвердите получение")[1]
    explanation = requests.post(URL + "/explain", json={"text": CONTROLS[1]}, timeout=10)
    explanation.raise_for_status()
    assert explanation.json()["contributions"]
    frame = pd.read_parquet(CORPUS, columns=["model_text"], filters=[("split", "==", "validation")])
    texts = frame[frame.model_text.str.len().le(500)].sample(n=100, random_state=SEED).model_text.tolist()
    start = perf_counter()
    serial = [predict(text) for text in texts]
    serial_seconds = perf_counter() - start
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=5) as pool:
        parallel = list(pool.map(predict, texts))
    concurrent_seconds = perf_counter() - start
    assert [r[:2] for r in serial] == [r[:2] for r in parallel]
    rows = []
    for label, results, elapsed in [("serial", serial, serial_seconds), ("concurrent", parallel, concurrent_seconds)]:
        durations = [r[2] for r in results]
        rows.append({"mode": label, "requests": len(results), "workers": 1 if label == "serial" else 5,
                     "median_ms": np.median(durations), "p95_ms": np.percentile(durations, 95),
                     "requests_per_second": len(results) / elapsed})
    (OUT / "api_performance.json").write_text(json.dumps({
        "health": health, "seed": SEED, "max_length": 500, "results": rows,
        "explanation_ms": explanation.json()["elapsed_ms"], "same_predictions": True,
    }, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "api_performance.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
