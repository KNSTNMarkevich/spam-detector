"""Validate a completed review against the current training sample."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from scripts.prepare_data import CLASSES, OUT, PROCESSED


DECISIONS = ["id", "decision", "corrected_label", "corrected_scenario", "note"]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)


def load_review(path: Path, template: pd.DataFrame) -> pd.DataFrame:
    if path.suffix != ".json":
        return read_csv(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    template_bytes = (OUT / "review_template.csv").read_bytes().replace(b"\r\n", b"\n")
    digest = sha256(template_bytes).hexdigest()
    if manifest["template_sha256"] != digest:
        raise ValueError("The manifest belongs to a different sample")
    decisions = pd.DataFrame(manifest["decisions"], columns=DECISIONS)
    fixed = template.drop(columns=DECISIONS[1:])
    return fixed.merge(decisions, on="id", how="outer", validate="one_to_one")


def validate(review: pd.DataFrame, template: pd.DataFrame) -> pd.DataFrame:
    if not review.columns.equals(template.columns) or not review.id.is_unique:
        raise ValueError("Check CSV columns, separator and unique IDs")
    fixed = ["id", "language", "label", "scenario", "text"]
    if not review[fixed].sort_values("id").reset_index(drop=True).equals(
        template[fixed].sort_values("id").reset_index(drop=True)
    ):
        raise ValueError("The review does not match the current sample")
    fields = ["decision", "corrected_label", "corrected_scenario", "note"]
    answers = review[fields].apply(lambda col: col.str.strip())
    decision = answers.decision
    valid = decision.isin(["ok", "fix", "unsure"])
    valid &= ~decision.eq("fix") | answers.corrected_label.isin(CLASSES)
    valid &= ~decision.isin(["fix", "unsure"]) | answers.note.ne("")
    valid &= decision.eq("fix") | (answers.corrected_label.eq("") & answers.corrected_scenario.eq(""))
    valid &= answers.corrected_label.eq("scam") | answers.corrected_scenario.eq("")
    if not valid.all():
        rows = (review.index[~valid] + 2).tolist()
        raise ValueError(f"Missing or invalid decisions in CSV rows: {rows[:10]} ({len(rows)} total)")
    return review.assign(**answers)


def apply_review(data: pd.DataFrame, review: pd.DataFrame) -> pd.DataFrame:
    """Apply confirmed changes only to reviewed training rows."""
    data = data.set_index("id")
    if not data.index.is_unique:
        raise ValueError("Duplicate corpus IDs")
    if not review.id.isin(data.index).all() or not data.loc[review.id, "split"].eq("train").all():
        raise ValueError("The review contains unknown or held-out rows")
    fixed = review[review.decision.eq("fix")].set_index("id")
    for row in fixed.itertuples():
        data.at[row.Index, "label"] = row.corrected_label
        if row.corrected_label != "scam" or row.corrected_scenario == "unknown":
            data.at[row.Index, "scenario"] = ""
        elif row.corrected_scenario:
            data.at[row.Index, "scenario"] = row.corrected_scenario
    data = data.drop(review.loc[review.decision.eq("unsure"), "id"])
    if data.groupby("group").label.nunique().gt(1).any():
        raise ValueError("Conflicting labels within a template. Review the group before training")
    return data.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("--apply", action="store_true", help="Write a separate reviewed corpus")
    args = parser.parse_args()
    try:
        template = read_csv(OUT / "review_template.csv")
        review = validate(load_review(args.review, template), template)
        if args.apply:
            data = pd.read_parquet(PROCESSED / "candidates.parquet")
            reviewed = apply_review(data, review)
            target = PROCESSED / "reviewed.parquet"
            if target.exists():
                raise ValueError(f"Existing output: {target}. Archive it before rerunning")
            reviewed.to_parquet(target, index=False)
            print(f"Reviewed corpus: {len(reviewed)} rows in {target}")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    summary = review.groupby(["language", "label", "decision"]).size().unstack(fill_value=0)
    summary.to_csv(OUT / "review_summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
