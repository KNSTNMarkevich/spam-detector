"""One-factor experiments on the fixed training and validation splits."""

import argparse
from hashlib import file_digest
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from scripts.train_baseline import CLASSES, SEED, git_state
from scripts.train_ensemble import CORPUS, OUT, TARGET, training_matrix
from src.spam_detector.ensemble import SoftVoting


def evaluate(predictions, validation):
    results = {}
    for language in ("all", "ru", "en"):
        mask = validation.language.eq(language) if language != "all" else np.ones(len(validation), bool)
        actual = validation.loc[mask, "label"].to_numpy()
        predicted = predictions[mask]
        scam = actual == "scam"
        results[language] = {
            "f1_macro": f1_score(actual, predicted, labels=CLASSES, average="macro"),
            "accuracy": float(np.mean(actual == predicted)),
            "scam_found": int(np.sum(scam & (predicted == "scam"))),
            "scam_total": int(scam.sum()),
            "safe_false_alarms": int(np.sum((actual == "safe") & (predicted != "safe"))),
        }
    return results


def record(name, settings, seconds, predictions, validation, rows):
    result = evaluate(predictions, validation)
    for language, metrics in result.items():
        rows.append({"experiment": name, "settings": settings, "language": language,
                     "fit_seconds": round(seconds, 2), **metrics})
    print(f"{name} | {settings} | F1={result['all']['f1_macro']:.4f} | "
          f"RU Scam={result['ru']['scam_found']}/{result['ru']['scam_total']}", flush=True)


def tune_classifiers(model, validation, rows):
    vectorizer = model.named_steps["tfidf"]
    voters = model.named_steps["classifier"].models
    train, labels = training_matrix(vectorizer)
    valid = vectorizer.transform(validation.model_text)
    for name, changes in [
        ("logistic", [{"C": 0.5}, {"C": 1.0}, {"C": 4.0}]),
        ("naive_bayes", [{"alpha": 0.01}, {"alpha": 0.5}, {"alpha": 1.0}]),
        ("random_forest", [{"max_depth": 64}, {"max_depth": 128}, {"n_estimators": 96},
                           {"class_weight": "balanced_subsample"}]),
    ]:
        base = voters[name]
        record(name, "reference", 0, base.predict(valid), validation, rows)
        for params in changes:
            classifier = clone(base).set_params(**params)
            start = perf_counter()
            classifier.fit(train, labels)
            elapsed = perf_counter() - start
            record(name, json.dumps(params), elapsed, classifier.predict(valid), validation, rows)
    svm = LinearSVC(C=1.0, random_state=SEED)
    start = perf_counter()
    svm.fit(train, labels)
    record("linear_svm", "C=1", perf_counter() - start, svm.predict(valid), validation, rows)


def tune_features(model, validation, rows):
    train = pd.read_parquet(CORPUS, columns=["label", "model_text"],
                            filters=[("split", "==", "train")])
    base = model.named_steps["tfidf"]
    logistic = model.named_steps["classifier"].models["logistic"]
    record("tfidf", "word 1-2 (reference)", 0, logistic.predict(base.transform(validation.model_text)),
           validation, rows)
    for analyzer, ngrams in [("word", (1, 1)), ("char_wb", (3, 4))]:
        vectorizer = clone(base).set_params(analyzer=analyzer, ngram_range=ngrams, dtype=np.float32)
        classifier = clone(logistic)
        start = perf_counter()
        matrix = vectorizer.fit_transform(train.model_text)
        classifier.fit(matrix, train.label)
        elapsed = perf_counter() - start
        del matrix
        predictions = classifier.predict(vectorizer.transform(validation.model_text))
        record("tfidf", f"{analyzer} {ngrams[0]}-{ngrams[1]}", elapsed, predictions, validation, rows)


def tune_combination(model, validation, rows):
    """Keep the original word features and compare the selected voters together."""
    vectorizer = model.named_steps["tfidf"]
    voters = model.named_steps["classifier"].models
    train, labels = training_matrix(vectorizer)
    valid = vectorizer.transform(validation.model_text)
    scores = []
    fitted = {}
    start = perf_counter()
    for name, changes in [
        ("logistic", {"C": 4.0}),
        ("naive_bayes", {"alpha": 0.01}),
        ("random_forest", {"max_depth": 128}),
    ]:
        voter = clone(voters[name]).set_params(**changes).fit(train, labels)
        if not np.array_equal(voter.classes_, model.classes_):
            raise ValueError("Class order differs between classifiers")
        scores.append(voter.predict_proba(valid))
        fitted[name] = voter
    elapsed = perf_counter() - start
    for weights in [(1, 1, 1), (4, 1, 1), (6, 1, 1), (8, 1, 1)]:
        mean = np.average(scores, axis=0, weights=weights)
        predicted = model.classes_[mean.argmax(axis=1)]
        settings = "C=4, alpha=0.01, depth=128, weights=" + ":".join(map(str, weights))
        record("tuned_voting", settings, elapsed, predicted, validation, rows)
        if weights == (4, 1, 1):
            voting = SoftVoting(fitted, weights=weights).fit(train, labels)
            candidate = Pipeline([("tfidf", vectorizer), ("classifier", voting)])
            np.testing.assert_allclose(candidate.predict_proba(validation.model_text), mean)
            target = TARGET.with_name("ensemble-v2.joblib")
            if not target.exists():
                joblib.dump(candidate, target, compress=3)
            restored = joblib.load(target)
            np.testing.assert_allclose(restored.predict_proba(validation.model_text), mean)
            print(f"Verified: {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["classifiers", "features", "combination"])
    args = parser.parse_args()
    manifest = json.loads((OUT / "ensemble-v1.json").read_text(encoding="utf-8"))
    with CORPUS.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != manifest["data_sha256"]:
            raise ValueError("Corpus differs from the original experiment")
    model = joblib.load(TARGET)
    validation = pd.read_parquet(CORPUS, columns=["language", "label", "model_text"],
                                 filters=[("split", "==", "validation")])
    rows = []
    with threadpool_limits(limits=1):
        if args.group == "classifiers":
            tune_classifiers(model, validation, rows)
        elif args.group == "features":
            tune_features(model, validation, rows)
        else:
            tune_combination(model, validation, rows)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / f"tuning_{args.group}.csv", index=False, float_format="%.6f")
    metadata = {"git": git_state(), "seed": SEED, "data_sha256": manifest["data_sha256"],
                "training_rows": manifest["train_rows"], "validation_rows": len(validation),
                "model": manifest["version"], "device": manifest["device"], "results": rows}
    (OUT / f"tuning_{args.group}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
