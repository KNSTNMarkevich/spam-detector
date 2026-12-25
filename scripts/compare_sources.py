"""Compare the original SMS corpus and the expanded corpus with one algorithm."""

import json
from hashlib import file_digest
from time import perf_counter

import joblib
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from scripts.audit_sources import MISHRA
from scripts.train_baseline import MODEL, OUT, SEED, VERSION, git_state, metrics
from scripts.train_ensemble import CORPUS


def main():
    baseline = json.loads((OUT / f"{VERSION}.json").read_text(encoding="utf-8"))
    with CORPUS.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != baseline["data_sha256"]:
            raise ValueError("Corpus differs from the original experiment")
    data = pd.read_parquet(
        CORPUS, columns=["id", "group", "split", "language", "channel", "source", "label", "model_text"],
        filters=[("split", "in", ["train", "validation"])],
    )
    train = data[data.split.eq("train")]
    valid = data[data.split.eq("validation")]
    original = train[train.source.eq(MISHRA)]
    if not train.id.is_unique or not valid.id.is_unique or set(train.id) & set(valid.id):
        raise ValueError("ID overlap")
    if set(train.group) & set(valid.group) or set(train.model_text) & set(valid.model_text):
        raise ValueError("Text or template overlap")
    groups = {
        "en_sms": valid[valid.language.eq("en") & valid.channel.eq("sms")],
        "ru": valid[valid.language.eq("ru")],
    }
    expanded = joblib.load(MODEL)
    limited = clone(expanded)
    with threadpool_limits(limits=1):
        start = perf_counter()
        limited.fit(original.model_text, original.label)
        elapsed = perf_counter() - start
    results = []
    for name, model, n, seconds in [
        ("mishra_soni", limited, len(original), elapsed),
        ("expanded", expanded, len(train), baseline["fit_seconds"]),
    ]:
        for subset, part in groups.items():
            predicted = model.predict(part.model_text)
            report = metrics(part.label, predicted)
            scam = report["classes"]["scam"]
            results.append({
                "training_set": name, "train_rows": n, "validation": subset,
                "validation_rows": len(part), "accuracy": report["accuracy"],
                "f1_macro": report["macro"]["f1-score"], "scam_recall": scam["recall"],
                "scam_found": round(scam["support"] * scam["recall"]),
                "scam_total": int(scam["support"]), "fit_seconds": round(seconds, 2),
            })
    table = pd.DataFrame(results)
    table.to_csv(OUT / "source_comparison.csv", index=False, float_format="%.6f")
    details = {"git": git_state(), "seed": SEED, "data_sha256": baseline["data_sha256"],
               "algorithm": VERSION, "device": baseline["device"], "results": results}
    (OUT / "source_comparison.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(table.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
