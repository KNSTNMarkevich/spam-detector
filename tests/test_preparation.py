"""Regression checks for the sampling and data isolation rules."""

import pandas as pd

from scripts.prepare_data import clean, review_sample, review_text, split_groups, template
from src.spam_detector.text import normalize


def test_contact_masking_preserves_amounts_and_negations():
    assert normalize("Не платите 1 000 000 рублей") == "Не платите 1 000 000 рублей"
    assert normalize("Телефон +7 (999) 555-12-34") == "Телефон [PHONE]"
    assert normalize("Не сообщайте код 123456") == "Не сообщайте код 123456"
    assert normalize("Пишите на info@example.org") == "Пишите на [EMAIL]"


def test_templates_ignore_numbers_and_links():
    assert template("Заказ 123 https://example.org/a") == template("заказ 2 https://example.org/b")
    assert template("Не сообщайте код") != template("Сообщайте код")


def test_conflicts_duplicates_and_external_texts_are_quarantined():
    rows = pd.DataFrame({
        "text": ["Code 1", "Code 2", "OK", "OK", "Notice", "notice", ""],
        "status": ["candidate"] * 4 + ["external", "candidate", "candidate"],
        "label": ["safe", "scam", "safe", "safe", "safe", "safe", "spam"],
        "origin": ["real"] * 7,
    })
    assert clean(rows).status.tolist() == [
        "conflict", "conflict", "candidate", "duplicate", "external", "external_overlap", "empty"
    ]


def test_translations_and_their_groups_stay_in_training():
    rows = pd.DataFrame({"group": ["A", "A", "B"], "origin": ["translated", "real", "written"]})
    assert split_groups(rows).eq("train").all()


def test_review_does_not_expose_eval_or_synthetic_rows():
    rows = [
        dict(id=f"{lang}-{label}-{i}", language=lang, label=label, scenario="",
             text="ok", group=f"{lang}-{label}-{i}", split="train" if i < 51 else "test",
             origin="written" if i == 50 else "real")
        for lang in ("ru", "en") for label in ("safe", "scam", "spam") for i in range(52)
    ]
    review = review_sample(pd.DataFrame(rows))
    assert len(review) == 300
    assert review.groupby(["language", "label"]).size().eq(50).all()
    assert not review.id.str.endswith(("-50", "-51")).any()
    assert review_text("=1+1").startswith("'")
    assert "example.org" not in review_text("https://example.org")
