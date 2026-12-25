"""Compare voting weights on validation without refitting any model."""

import numpy as np
import pandas as pd
import joblib

from scripts.train_ensemble import CORPUS, OUT, TARGET
from scripts.train_baseline import metrics


def main():
    model = joblib.load(TARGET)
    voters = model.named_steps["classifier"]
    validation = pd.read_parquet(CORPUS, columns=["language", "label", "model_text"],
                                 filters=[("split", "==", "validation")])
    features = model.named_steps["tfidf"].transform(validation.model_text)
    scores = np.stack([voter.predict_proba(features) for voter in voters.models.values()])
    rows = []
    for weights in [(1, 1, 1), (2, 1, 1), (4, 1, 1), (6, 1, 1), (8, 1, 1),
                    (4, 1, 0), (8, 1, 0), (1, 0, 0)]:
        mean = np.average(scores, axis=0, weights=weights)
        predicted = voters.classes_[mean.argmax(axis=1)]
        for language in ("all", "ru", "en"):
            mask = validation.language.eq(language) if language != "all" else np.ones(len(validation), bool)
            actual = validation.loc[mask, "label"]
            report = metrics(actual, predicted[mask])
            scam = report["classes"]["scam"]
            rows.append({
                "weights": ":".join(map(str, weights)), "language": language,
                "f1_macro": report["macro"]["f1-score"], "accuracy": report["accuracy"],
                "scam_found": round(scam["recall"] * scam["support"]),
                "scam_total": int(scam["support"]), "scam_precision": scam["precision"],
                "safe_false_alarms": int(((actual == "safe") & (predicted[mask] != "safe")).sum()),
            })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "voting_weights.csv", index=False, float_format="%.6f")
    print(result[result.language.ne("en")].to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
