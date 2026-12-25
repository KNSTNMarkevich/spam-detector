"""Inventory the original corpora without exporting message contents."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUTPUT = ROOT / "outputs" / "source_audit.csv"
MISHRA = "Dataset_5971.zip"
SOURCES = (
    MISHRA,
    "shield_train.csv",
    "shield_val.csv",
    "shield_test.csv",
    "telegram.parquet",
    "saq_a.jsonl",
    "saq_b.jsonl",
    "saq_c.jsonl",
    "ru_rf_collected.jsonl",
    "ru_rf2_collected.jsonl",
)


def read_source(path: Path) -> pd.DataFrame:
    if path.name == MISHRA:
        with ZipFile(path) as archive, archive.open("Dataset_5971.csv") as stream:
            frame = pd.read_csv(stream, encoding="utf-8-sig", keep_default_na=False)
        return frame.rename(columns={"TEXT": "text", "LABEL": "label"})
    if path.suffix == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    if path.suffix == ".parquet":
        return pd.read_parquet(path, columns=["text", "label"])
    with path.open(encoding="utf-8-sig") as stream:
        return pd.DataFrame.from_records(json.loads(line) for line in stream if line.strip())


def label_counts(labels: pd.Series) -> str:
    counts = labels.astype("string").fillna("<missing>").value_counts().to_dict()
    return json.dumps(counts, ensure_ascii=False, sort_keys=True)


def main() -> None:
    records = []
    shield_total = 0
    for filename in SOURCES:
        path = RAW / filename
        frame = read_source(path)
        texts = frame["text"].astype("string")
        empty = texts.fillna("").str.strip().eq("")
        # Count extra occurrences of exact, non-empty texts after the first.
        duplicates = int(texts[~empty].duplicated().sum())
        labels = frame["label"].astype("string").fillna("").str.strip().str.casefold()
        lengths = texts[~empty].str.len()
        distinct = labels[~empty].groupby(texts[~empty]).nunique()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        records.append({
            "filename": filename,
            "rows": len(frame),
            "empty_text": int(empty.sum()),
            "empty_label": int(labels.eq("").sum()),
            "min_length": lengths.min(),
            "median_length": lengths.median(),
            "max_length": lengths.max(),
            "duplicate_text": duplicates,
            "duplicates_trimmed": int(texts[~empty].str.strip().duplicated().sum()),
            "conflicting_texts": int((distinct > 1).sum()),
            "sha256": digest,
            "label_counts": label_counts(frame["label"]),
        })

        if filename == MISHRA:
            print(f"Mishra: {label_counts(labels)}")
            print(f"Duplicate rows: {duplicates}")
            print(f"Repeated distinct texts: {texts[~empty].value_counts().gt(1).sum()}")
            print(f"Texts with conflicting labels: {(distinct > 1).sum()}")
        if filename.startswith("shield_"):
            count = int(frame["source"].eq("mishra_soni").sum())
            print(f"{filename}: mishra_soni={count}")
            shield_total += count

    print(f"Shield rows to exclude when merging: {shield_total}")
    OUTPUT.parent.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(OUTPUT, index=False, encoding="utf-8")
    print(f"Audit: {OUTPUT}")


if __name__ == "__main__":
    main()
