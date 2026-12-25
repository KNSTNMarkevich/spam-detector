"""Fit the first classifier and record validation results."""

from hashlib import file_digest
import json
import platform
import subprocess
from time import perf_counter

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

from scripts.prepare_data import CLASSES, OUT, PROCESSED, ROOT, SEED
from src.spam_detector.text import normalize


VERSION = "baseline-v1"
MODEL = ROOT / "models" / f"{VERSION}.joblib"
CONTROLS = [
    "Никому не сообщайте код из SMS",
    "Получите посылку, срочно пришлите код из SMS",
    "Your account has been suspended. Click here to verify your password.",
    "Can we meet for lunch tomorrow?",
]


def metrics(actual, predicted):
    report = classification_report(actual, predicted, labels=CLASSES, output_dict=True,
                                   zero_division=0)
    return {"accuracy": accuracy_score(actual, predicted), "macro": report["macro avg"],
            "classes": {label: report[label] for label in CLASSES}}


def git_state():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        changes = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
        return {"commit": commit, "dirty": bool(changes)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def main():
    corpus = PROCESSED / "reviewed.parquet"
    if MODEL.exists():
        raise FileExistsError(f"Existing model: {MODEL}. Set a new version for the next run.")
    data = pd.read_parquet(corpus, columns=["split", "language", "label", "model_text"],
                           filters=[("split", "in", ["train", "validation"])])
    train = data[data.split.eq("train")]
    validation = data[data.split.eq("validation")]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                 max_features=100_000, preprocessor=normalize)
    classifier = LogisticRegression(C=2.0, max_iter=500, random_state=SEED)
    model = Pipeline([("tfidf", vectorizer), ("classifier", classifier)])
    start = perf_counter()
    model.fit(train.model_text, train.label)
    elapsed = perf_counter() - start
    predicted = model.predict(validation.model_text)
    results = {"all": metrics(validation.label, predicted)}
    for language in ["ru", "en"]:
        mask = validation.language.eq(language)
        results[language] = metrics(validation.loc[mask, "label"], predicted[mask])
    with corpus.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    details = {
        "version": VERSION, "data_sha256": digest, "git": git_state(),
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "device": platform.processor() or platform.machine(), "seed": SEED,
        "train_rows": len(train), "validation_rows": len(validation),
        "fit_seconds": round(elapsed, 2), "model": MODEL.relative_to(ROOT).as_posix(),
        "features": len(vectorizer.vocabulary_), "classes": model.classes_.tolist(),
        "parameters": {"tfidf": vectorizer.get_params(), "classifier": classifier.get_params()},
        "validation": results, "control_probabilities": model.predict_proba(CONTROLS).tolist(),
    }
    details["parameters"]["tfidf"]["preprocessor"] = "src.spam_detector.text.normalize"
    details["parameters"]["tfidf"]["dtype"] = str(vectorizer.dtype)
    MODEL.parent.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    joblib.dump(model, MODEL, compress=3)
    (OUT / f"{VERSION}.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(f"{VERSION} | {len(train)} train | {len(validation)} validation | {elapsed:.1f} s")
    for scope, result in results.items():
        print(f"{scope}: accuracy={result['accuracy']:.4f}, F1-macro={result['macro']['f1-score']:.4f}")
    print(f"Saved: {MODEL}")


if __name__ == "__main__":
    main()
