"""Train the remaining voters, evaluate on validation and save the ensemble."""

from hashlib import file_digest
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import vstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from scripts.train_baseline import CONTROLS, MODEL, OUT, PROCESSED, SEED, VERSION, git_state, metrics
from src.spam_detector.ensemble import SoftVoting


NAME = "ensemble-v1"
TARGET = MODEL.with_name(f"{NAME}.joblib")
CORPUS = PROCESSED / "reviewed.parquet"


def training_matrix(vectorizer):
    features, labels = [], []
    batches = pq.ParquetFile(CORPUS).iter_batches(
        batch_size=1024, columns=["split", "model_text", "label"], use_threads=False
    )
    for batch in batches:
        rows = batch.to_pandas()
        train = rows[rows.split.eq("train")]
        if not train.empty:
            features.append(vectorizer.transform(train.model_text).astype(np.float32))
            labels.extend(train.label)
    return vstack(features, format="csr"), np.asarray(labels)


def calculate_example(model):
    features = model.named_steps["tfidf"].transform([CONTROLS[1]])
    voting = model.named_steps["classifier"]
    scores = {name: voter.predict_proba(features)[0] for name, voter in voting.models.items()}
    result = model.predict_proba([CONTROLS[1]])[0]
    np.testing.assert_allclose(result, np.mean(list(scores.values()), axis=0), atol=1e-12)
    table = pd.DataFrame.from_dict({**scores, "soft_voting": result}, orient="index",
                                   columns=voting.classes_)
    np.testing.assert_allclose(table.sum(axis=1), 1.0, atol=1e-12)
    table["prediction"] = table.idxmax(axis=1)
    table.to_csv(OUT / "voting_example.csv", index_label="model", float_format="%.8f")
    return table


def main():
    if TARGET.exists():
        raise FileExistsError(f"Existing model: {TARGET}")
    baseline = json.loads((OUT / f"{VERSION}.json").read_text(encoding="utf-8"))
    with CORPUS.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != baseline["data_sha256"]:
        raise ValueError("Baseline and ensemble must use the same corpus")
    base = joblib.load(MODEL)
    vectorizer = base.named_steps["tfidf"]
    voters = {
        "logistic": base.named_steps["classifier"],
        "naive_bayes": MultinomialNB(alpha=0.1),
        "random_forest": RandomForestClassifier(
            n_estimators=48, max_depth=32, min_samples_leaf=2, max_features="sqrt",
            random_state=SEED, n_jobs=1,
        ),
    }
    print("Preparing sparse training features...", flush=True)
    features, labels = training_matrix(vectorizer)
    if len(labels) != baseline["train_rows"]:
        raise ValueError("Training row count mismatch")
    times = {}
    for name in ("naive_bayes", "random_forest"):
        start = perf_counter()
        voters[name].fit(features, labels)
        times[name] = round(perf_counter() - start, 2)
        print(f"{name}: {times[name]} s", flush=True)
    voting = SoftVoting(voters).fit(features, labels)
    del features, labels
    model = Pipeline([("tfidf", vectorizer), ("classifier", voting)])
    validation = pd.read_parquet(CORPUS, columns=["language", "label", "model_text"],
                                 filters=[("split", "==", "validation")])
    features = vectorizer.transform(validation.model_text)
    all_models = {**voters, "soft_voting": model.named_steps["classifier"]}
    results = {}
    records = []
    for name, classifier in all_models.items():
        predictions = classifier.predict(features)
        results[name] = {}
        for language in ("all", "ru", "en"):
            mask = validation.language.eq(language) if language != "all" else np.ones(len(validation), bool)
            actual = validation.loc[mask, "label"]
            report = metrics(actual, predictions[mask])
            results[name][language] = report
            scam = report["classes"]["scam"]
            records.append({
                "model": name, "language": language, "accuracy": report["accuracy"],
                "f1_macro": report["macro"]["f1-score"], "scam_recall": scam["recall"],
                "scam_found": round(scam["support"] * scam["recall"]), "scam_total": int(scam["support"]),
            })
    if results["logistic"]["all"] != baseline["validation"]["all"]:
        raise ValueError("Baseline metrics changed")
    table = pd.DataFrame(records)
    table.to_csv(OUT / "ensemble_validation.csv", index=False, float_format="%.6f")
    print(table.to_string(index=False, float_format="%.4f"))
    print(calculate_example(model).to_string(float_format="%.5f"))
    details = {
        "version": NAME, "data_sha256": digest, "git": git_state(), "seed": SEED,
        "baseline": VERSION, "train_rows": baseline["train_rows"], "validation_rows": len(validation),
        "device": baseline["device"], "fit_seconds": times, "model": TARGET.relative_to(MODEL.parents[1]).as_posix(),
        "parameters": {name: voter.get_params() for name, voter in voters.items()},
        "validation": results, "classes": model.classes_.tolist(),
        "control_probabilities": model.predict_proba(CONTROLS).tolist(),
    }
    joblib.dump(model, TARGET, compress=3)
    (OUT / f"{NAME}.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(f"Saved: {TARGET}")


if __name__ == "__main__":
    main()
