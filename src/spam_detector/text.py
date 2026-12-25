"""Text preprocessing shared by training and inference."""

import re
import unicodedata


URL = re.compile(r"https?://\S+|www\.\S+|<url>", re.I)
EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+|<email_address>", re.I)
PHONE = re.compile(
    r"(?<!\w)(?:\+?\d[\d ()-]{6,}\d|<phone_number>)(?!\w)", re.I
)
AMOUNT = re.compile(r"\d{1,3}(?: \d{3})+")


def _mask_phone(match: re.Match[str]) -> str:
    value = match.group()
    if value.startswith("<"):
        return " [PHONE] "
    if AMOUNT.fullmatch(value) or not 8 <= sum(c.isdigit() for c in value) <= 15:
        return value
    return " [PHONE] "


def normalize(text: str) -> str:
    """Keep negations and amounts, replace common contact details."""
    value = unicodedata.normalize("NFKC", text)
    value = URL.sub(" [URL] ", value)
    value = EMAIL.sub(" [EMAIL] ", value)
    value = PHONE.sub(_mask_phone, value)
    return " ".join(value.split())
