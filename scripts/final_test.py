"""Freeze the protocol first, then evaluate the held-out split without tuning."""
import argparse
import json
from hashlib import file_digest

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.benchmark_models import load_predictor
from scripts.fetch_encoder import ENCODER, REVISION
from scripts.train_baseline import CLASSES, MODEL, ROOT, SEED, git_state, metrics
from scripts.train_ensemble import CORPUS, OUT, TARGET
from src.spam_detector.api import CONFIDENCE_THRESHOLD
from src.spam_detector.rules import detect_scenario


PROTOCOL = ROOT / "data" / "evaluation_protocol.json"
FINAL = OUT / "final"
NAMES = ["baseline-v1", "ensemble-v1", "ensemble-v2", "linear-svm", "minilm", "minilm-finetuned"]
SCENARIO_MAP = {
    "bank_account": "Банк", "bank_security": "Банк", "safe_account": "Банк",
    "delivery": "Доставка", "family_impersonation": "Подмена знакомого",
    "fake_acquaintance": "Подмена знакомого", "fake_friend": "Подмена знакомого",
    "relatives": "Подмена знакомого", "job_task": "Вакансия", "job": "Вакансия",
    "investment": "Инвестиции", "investment_crypto": "Инвестиции",
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def protocol():
    files = [CORPUS, MODEL, TARGET, TARGET.with_name("ensemble-v2.joblib"),
             ENCODER / "finetuned-v1.pt", ENCODER / "model.safetensors",
             ENCODER / "model_quint8_avx2.onnx", ENCODER / "tokenizer.json",
             ENCODER / "config.json", ROOT / "src/spam_detector/rules.py",
             ROOT / "src/spam_detector/api.py", ROOT / "src/spam_detector/text.py",
             ROOT / "src/spam_detector/ensemble.py", ROOT / "scripts/final_test.py"]
    return {
        "version": "v3", "seed": SEED, "model_revision": REVISION, "models": NAMES,
        "primary": "ensemble-v2", "baseline": "baseline-v1", "threshold": CONFIDENCE_THRESHOLD,
        "classes": CLASSES, "evaluation": "test, all rows before abstention, macro P/R/F1 and accuracy",
        "expected_rows": 6552, "external_control": "reserved.parquet status=external, separate",
        "scenario_mapping": SCENARIO_MAP,
        "sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in files},
    }


def verify():
    expected = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if expected != json.loads(json.dumps(protocol())):
        raise ValueError("Frozen experiment inputs differ")


def save_results(name, frame, predicted):
    result = {}
    for language in ("all", "ru", "en"):
        mask = frame.language.eq(language) if language != "all" else np.ones(len(frame), bool)
        actual = frame.loc[mask, "label"]
        if actual.empty:
            continue
        report = metrics(actual, predicted[mask])
        report["safe_false_alarms"] = int(((actual == "safe") & (predicted[mask] != "safe")).sum())
        result[language] = report
    (FINAL / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(name, round(result["all"]["macro"]["f1-score"], 4), flush=True)


def evaluate_application(test, model):
    scores = model.predict_proba(test.model_text)
    predicted = model.classes_[scores.argmax(axis=1)]
    uncertain = scores.max(axis=1) < CONFIDENCE_THRESHOLD
    output = test[["id", "language", "channel", "label", "scenario"]].copy()
    output["prediction"] = predicted
    output["confidence"] = scores.max(axis=1)
    output["uncertain"] = uncertain
    output["detected_scenario"] = [
        detect_scenario(text) if label == "scam" and not abstain else None
        for text, label, abstain in zip(test.text, predicted, uncertain)
    ]
    output.to_csv(FINAL / "application.csv", index=False)
    external = pd.read_parquet(CORPUS.with_name("reserved.parquet"), filters=[("status", "==", "external")])
    if len(external) != 234 or set(external.group) & set(test.group):
        raise ValueError("External control changed")
    save_results("external", external, model.predict(external.model_text))


def run_cpu():
    from scripts.compare_embeddings import load_encoder, embeddings, CHUNK_SIZE
    frame = pd.read_parquet(CORPUS, filters=[("split", "in", ["train", "validation"])])
    test = pd.read_parquet(CORPUS, filters=[("split", "==", "test")])
    if len(test) != 6552 or set(frame.group) & set(test.group) or set(frame.id) & set(test.id):
        raise ValueError("Unexpected validation or test overlap")
    with threadpool_limits(limits=1):
        for name in NAMES[:-2]:
            if (FINAL / f"{name}.json").exists():
                continue
            predict = load_predictor(name, frame)
            save_results(name, test, predict(test.model_text))
        if not (FINAL / "external.json").exists():
            evaluate_application(test, joblib.load(TARGET.with_name("ensemble-v2.joblib")))
        predict = load_predictor("minilm", frame)
        predictions = []
        for offset in range(0, len(test), CHUNK_SIZE):
            predictions.extend(predict(test.model_text.iloc[offset:offset+CHUNK_SIZE].tolist()))
        save_results("minilm", test, np.array(predictions))


def run_gpu():
    import torch
    from scripts.finetune_minilm import MiniLMClassifier, CHECKPOINT, load_tokenizer, build_batch
    test = pd.read_parquet(CORPUS, filters=[("split", "==", "test")])
    model = MiniLMClassifier()
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if set(state) != {key for key, value in model.named_parameters() if value.requires_grad}:
        raise ValueError("Invalid checkpoint")
    model.load_state_dict(state, strict=False)
    model.cuda().eval()
    tokenizer = load_tokenizer()
    predicted = []
    with torch.inference_mode():
        for offset in range(0, len(test), 32):
            rows = test.iloc[offset:offset+32]
            ids, mask, _ = build_batch(tokenizer, rows.model_text.tolist(), rows.label.tolist())
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                predicted.extend(model(ids, mask).argmax(dim=1).cpu().tolist())
    save_results("minilm-finetuned", test, np.asarray(CLASSES)[predicted])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "cpu", "gpu"])
    args = parser.parse_args()
    if args.action == "freeze":
        if PROTOCOL.exists() or FINAL.exists():
            raise FileExistsError("Protocol or final results already exist")
        PROTOCOL.write_text(json.dumps(protocol(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return
    verify()
    FINAL.mkdir(exist_ok=True)
    marker = FINAL / f"{args.action}_run.json"
    if marker.exists():
        raise FileExistsError("The evaluation has already completed")
    if args.action == "cpu":
        run_cpu()
    else:
        run_gpu()
    marker.write_text(json.dumps({"git": git_state(), "protocol_sha256": digest(PROTOCOL)}, indent=2),
                      encoding="utf-8")


if __name__ == "__main__":
    main()
