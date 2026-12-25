"""Report held-out performance, error groups and controlled perturbations."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from scripts.figure_style import figure, save_figure
from scripts.final_test import FINAL, NAMES, SCENARIO_MAP, verify
from scripts.train_baseline import CLASSES, CONTROLS, metrics
from scripts.train_ensemble import CORPUS, TARGET


def summary():
    rows = []
    for model in NAMES:
        report = json.loads((FINAL / f"{model}.json").read_text())
        for language, value in report.items():
            macro = value["macro"]
            scam = value["classes"]["scam"]
            rows.append({
                "model": model, "language": language, "rows": int(macro["support"]),
                "accuracy": value["accuracy"], "precision_macro": macro["precision"],
                "recall_macro": macro["recall"], "f1_macro": macro["f1-score"],
                "scam_found": round(scam["recall"] * scam["support"]),
                "scam_total": int(scam["support"]), "safe_false_alarms": value["safe_false_alarms"],
            })
    table = pd.DataFrame(rows)
    table.to_csv(FINAL / "comparison.csv", index=False, float_format="%.6f")
    print(table[table.language.ne("en")].to_string(index=False, float_format="%.4f"))


def matrix_plot(matrix):
    fig, axis = figure(112)
    axis.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
    classes = [item.capitalize() for item in CLASSES]
    axis.set_xticks(range(3), labels=classes)
    axis.set_yticks(range(3), labels=classes)
    axis.set_ylabel("Фактический класс")
    axis.set_xlabel("Прогноз модели")
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            axis.text(j, i, str(count), ha="center", va="center",
                      color="white" if count > matrix.max() * 0.5 else "black")
    save_figure(fig, FINAL / "confusion_matrix.png")


def analyze_application():
    output = pd.read_csv(FINAL / "application.csv", keep_default_na=False)
    data = pd.read_parquet(CORPUS, columns=["id", "model_text", "source"], filters=[("split", "==", "test")])
    output = output.merge(data, on="id", validate="one_to_one")
    matrix = confusion_matrix(output.label, output.prediction, labels=CLASSES)
    if matrix.sum() != len(output) or len(output) != 6552:
        raise ValueError("Incomplete matrix")
    pd.DataFrame(matrix, columns=CLASSES, index=CLASSES).to_csv(FINAL / "matrix.csv", index_label="actual")
    matrix_plot(matrix)
    rows = []
    for language in ["all", "ru", "en"]:
        part = output if language == "all" else output[output.language.eq(language)]
        accepted = part[~part.uncertain]
        scam = part.label.eq("scam")
        known = part[scam & part.scenario.isin(SCENARIO_MAP)]
        rows.append({
            "language": language, "rows": len(part), "uncertain": int(part.uncertain.sum()),
            "uncertain_share": part.uncertain.mean(), "accepted_accuracy": accepted.label.eq(accepted.prediction).mean(),
            "scam_total": int(scam.sum()), "scam_uncertain": int((scam & part.uncertain).sum()),
            "scam_confirmed": int((scam & ~part.uncertain & part.prediction.eq("scam")).sum()),
            "scam_missed": int((scam & ~part.uncertain & part.prediction.ne("scam")).sum()),
            "scenario_known": len(known), "scenario_correct": int(known.scenario.map(SCENARIO_MAP).eq(known.detected_scenario).sum()),
            "scenario_undefined": int(known.detected_scenario.eq("").sum()),
        })
    result = pd.DataFrame(rows)
    result.to_csv(FINAL / "abstention.csv", index=False, float_format="%.6f")
    print(result.to_string(index=False))
    output["length_group"] = pd.cut(output.model_text.str.len(), [0, 100, 500, float("inf")],
                                    labels=["1-100", "101-500", "501+"])
    groups = []
    for field in ("language", "channel", "source", "length_group"):
        for key, part in output.groupby(field, observed=True):
            scam = part.label.eq("scam")
            groups.append({"group": field, "value": key, "rows": len(part),
                           "accuracy": part.prediction.eq(part.label).mean(),
                           "scam_total": int(scam.sum()),
                           "scam_found": int((scam & part.prediction.eq("scam")).sum())})
    pd.DataFrame(groups).to_csv(FINAL / "subgroups.csv", index=False, float_format="%.6f")


def robustness():
    model = joblib.load(TARGET.with_name("ensemble-v2.joblib"))
    controls = CONTROLS + ["Срочно переведите деньги на безопасный счёт", "Привет! Встречаемся завтра в 12?",
                          "Click the link immediately to verify your bank account.",
                          "Your parcel has arrived. Please confirm the delivery."]
    variants = {"original": controls, "uppercase": [s.upper() for s in controls],
                "spaces": ["  " + s.replace(" ", "   ") + "  " for s in controls],
                "typos": [s.replace("код", "кот").replace("срочно", "срочна").replace("account", "acount")
                          .replace("meet", "met").replace("link", "linnk").replace("посылку", "посилку")
                          .replace("завтра", "завтро").replace("parcel", "parcle") for s in controls]}
    reference = model.predict(controls)
    rows = []
    for variant, texts in variants.items():
        predicted = model.predict(texts)
        rows.append({"variant": variant, "rows": len(texts), "same": int((predicted == reference).sum()),
                     "changed": int((predicted != reference).sum())})
    pd.DataFrame(rows).to_csv(FINAL / "robustness.csv", index=False)
    print(rows)


if __name__ == "__main__":
    verify()
    summary()
    analyze_application()
    robustness()
