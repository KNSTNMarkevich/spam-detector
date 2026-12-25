"""Compare abstention rules on validation, retaining the full three-class metrics."""
import json
from hashlib import file_digest

import joblib
import numpy as np
import pandas as pd

from scripts.train_baseline import git_state
from scripts.train_ensemble import CORPUS, OUT, TARGET


def main():
    model = joblib.load(TARGET.with_name("ensemble-v2.joblib"))
    valid = pd.read_parquet(CORPUS, columns=["language", "label", "model_text"],
                            filters=[("split", "==", "validation")])
    probabilities = model.predict_proba(valid.model_text)
    ranked = np.sort(probabilities, axis=1)
    confidence = ranked[:, -1]
    margin = ranked[:, -1] - ranked[:, -2]
    predicted = model.classes_[probabilities.argmax(axis=1)]
    labels = valid.label.to_numpy()
    rows = []
    for rule, scores, thresholds in [
        ("confidence", confidence, (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)),
        ("margin", margin, (0.1, 0.15, 0.2, 0.25, 0.3, 0.4)),
    ]:
        for threshold in thresholds:
            for language in ("all", "ru", "en"):
                selected = valid.language.eq(language).to_numpy() if language != "all" else np.ones(len(valid), bool)
                accepted = selected & (scores >= threshold)
                uncertain = selected & ~accepted
                scam = selected & (labels == "scam")
                rows.append({
                    "rule": rule, "threshold": threshold, "language": language,
                    "total": int(selected.sum()), "uncertain": int(uncertain.sum()),
                    "uncertain_share": float(uncertain.sum() / selected.sum()),
                    "accepted_accuracy": float(np.mean(labels[accepted] == predicted[accepted])),
                    "scam_total": int(scam.sum()),
                    "scam_confirmed": int((scam & accepted & (predicted == "scam")).sum()),
                    "scam_uncertain": int((scam & uncertain).sum()),
                    "scam_missed": int((scam & accepted & (predicted != "scam")).sum()),
                    "safe_false_alarms": int((accepted & (labels == "safe") & (predicted != "safe")).sum()),
                })
    table = pd.DataFrame(rows)
    assert (table.scam_confirmed + table.scam_uncertain + table.scam_missed == table.scam_total).all()
    table.to_csv(OUT / "thresholds.csv", index=False, float_format="%.6f")
    with CORPUS.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    (OUT / "thresholds.json").write_text(json.dumps({
        "git": git_state(), "data_sha256": digest, "model": "ensemble-v2",
        "validation_rows": len(valid), "results": rows
    }, indent=2), encoding="utf-8")
    print(table[table.language.ne("en")].to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
