"""Build a provisional corpus and review sample. No models are fitted here."""

from hashlib import sha256
from pathlib import Path
import re

import pandas as pd

from scripts.audit_sources import MISHRA, RAW, ROOT, SOURCES, read_source
from src.spam_detector.text import normalize

SEED = 42
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
CLASSES = ("safe", "spam", "scam")


def template(text: str) -> str:
    """Group likely copies without changing the model input."""
    value = normalize(text).casefold().replace("ё", "е")
    value = re.sub(r"\[phone\]|<number>|\d+", " num ", value)
    return " ".join(value.split())


def load_file(name: str) -> pd.DataFrame:
    raw = read_source(RAW / name)
    text = raw.text.fillna("").astype(str)
    label = raw.label.astype(str).str.strip().str.lower()
    df = pd.DataFrame({
        "id": [f"{Path(name).stem}-{i}" for i in range(len(raw))],
        "file": name, "source": name, "original_label": label,
        "raw_text": text, "text": text.str.strip(), "scenario": "",
        "language": "en", "channel": "sms", "origin": "real",
        "status": "candidate",
    })
    if name == MISHRA:
        df["label"] = label.map({"ham": "safe", "smishing": "scam", "spam": "spam"})
    elif name.startswith("shield_"):
        df[["source", "origin", "channel"]] = raw[["source", "origin", "channel"]]
        df["label"] = label
        df["scenario"] = raw.family.where(label.eq("scam"), "")
        df.loc[raw.source.eq("mishra_soni"), "status"] = "source_overlap"
        # Shield lacks a stable key connecting translations to original texts.
        df.loc[df.status.eq("candidate") & raw.origin.eq("translated"), "status"] = "unlinked_translation"
    elif name == "telegram.parquet":
        df["language"], df["channel"], df["origin"] = "ru", "chat", "unverified"
        df["label"] = label.map({"0": "safe", "1": "spam"})
        # The binary source does not distinguish fraud. Inspect before training.
        df.loc[~text.str.contains("[а-яА-ЯёЁ]"), "status"] = "check_language"
    else:
        df["language"] = raw.language
        df["label"] = label.map({"0": "safe", "legit": "safe", "1": "scam", "scam": "scam"})
        df["scenario"] = raw.scheme.where(df.label.eq("scam"), "")
        df["origin"] = "quoted"
        if "kind" in raw:
            df["channel"] = raw.kind.replace("messenger", "chat")
            keep = raw.language.eq("ru") & raw.kind.isin(["sms", "messenger"])
            df.loc[~keep, "status"] = "outside_scope"
            df.loc[keep, "status"] = "external"
        else:
            df["channel"] = "unknown"
    if not df.label.isin(CLASSES).all():
        raise ValueError(f"{name}: unknown class")
    return df


def group_id(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    df["group"] = df.text.map(template).map(group_id)
    df["model_text"] = df.text.map(normalize)
    active = df.status.eq("candidate")
    df.loc[active & df.text.eq(""), "status"] = "empty"
    held = df.loc[df.status.eq("external"), "group"]
    df.loc[active & df.group.isin(held), "status"] = "external_overlap"
    active = df.status.eq("candidate")
    conflicts = df[active].groupby("group").label.nunique()
    df.loc[active & df.group.isin(conflicts[conflicts > 1].index), "status"] = "conflict"
    # Preserve the original corpus and prefer real texts over generated copies.
    pool = df[df.status.eq("candidate")].copy()
    pool["priority"] = pool.origin.map({"written": 2, "translated": 1}).fillna(0)
    pool = pool.sort_values("priority", kind="stable")
    df.loc[pool[pool.model_text.duplicated()].index, "status"] = "duplicate"
    return df


def split_groups(df: pd.DataFrame) -> pd.Series:
    # Deterministic assignment by template. Synthetic/translated groups stay in train.
    train_only = df.loc[df.origin.isin(["written", "translated"]), "group"]
    buckets = df.group.map(lambda g: int(group_id(f"{SEED}-{g}")[:8], 16) % 100)
    split = pd.Series("train", index=df.index)
    split.loc[buckets >= 70] = "validation"
    split.loc[buckets >= 85] = "test"
    split.loc[df.group.isin(train_only)] = "train"
    return split


def review_text(value: str) -> str:
    value = normalize(value)
    return "'" + value if value.startswith(("=", "+", "-", "@")) else value


def review_sample(data: pd.DataFrame) -> pd.DataFrame:
    train = data[data.split.eq("train") & ~data.origin.isin(["written", "translated"])]
    # Spread the review across templates and both languages.
    unique = train.sample(frac=1, random_state=SEED).drop_duplicates("group")
    sample = unique.groupby(["language", "label"]).sample(n=50, random_state=SEED)
    sample = sample.sample(frac=1, random_state=SEED).reset_index(drop=True)
    if len(sample) != 300:
        raise ValueError("Check coverage of the six language/class pairs")
    review = sample[["id", "language", "label", "scenario", "text"]].copy()
    review["text"] = review.text.map(review_text)
    return review.assign(decision="", corrected_label="", corrected_scenario="", note="")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    frame = clean(pd.concat([load_file(name) for name in SOURCES], ignore_index=True))
    data = frame[frame.status.eq("candidate")].copy()
    data["split"] = split_groups(data)
    if data.groupby("group").split.nunique().max() != 1:
        raise ValueError("Template leakage")
    if not data.id.is_unique or not data.model_text.is_unique:
        raise ValueError("Duplicate record or model input")
    if data.loc[data.split.ne("train"), "origin"].isin(["written", "translated"]).any():
        raise ValueError("Synthetic or translated text in evaluation")
    if len(frame) != sum(frame.status.value_counts()):
        raise ValueError("Row count mismatch")
    columns = ["split", "language", "label"]
    counts = data.groupby(columns).size()
    if len(counts) != 18:
        raise ValueError("A language/class pair is missing in a split")
    sample = review_sample(data)
    data.to_parquet(PROCESSED / "candidates.parquet", index=False)
    frame[frame.status.ne("candidate")].to_parquet(PROCESSED / "reserved.parquet", index=False)
    counts.to_csv(OUT / "splits.csv", header=["rows"])
    for filename, rows, fields in [
        ("selection", frame, ["file", "status"]),
        ("coverage", data, ["language", "channel", "origin", "label"]),
        ("scenarios", data[data.label.eq("scam")], ["language", "scenario"]),
    ]:
        rows.groupby(fields).size().to_csv(OUT / f"{filename}.csv", header=["rows"])
    sample.to_csv(OUT / "review_template.csv", sep=";", index=False, encoding="utf-8-sig")
    print(frame.status.value_counts().to_string())
    print(counts.unstack().to_string())
    print("Preliminary splits. Review labels before training.")


if __name__ == "__main__":
    main()
