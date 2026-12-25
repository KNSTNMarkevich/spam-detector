"""Explain explicit requests and identify a single fraud scenario in RU/EN text."""
import re

from src.spam_detector.contracts import Indicator


SCENARIOS = {
    "Доставка": r"посылк\w*|доставк\w*|курьер\w*|parcel|package|delivery|courier|shipment",
    "Банк": r"банк\w*|карт\w*|сч[её]т\w*|bank(?:ing)?|card|account",
    "Подмена знакомого": r"мам[аы]|пап[аы]|друг\w*|знаком\w*|mom|mum|dad|friend|relative",
    "Вакансия": r"ваканси\w*|работ\w*|подработ\w*|заработ\w*|job|vacancy|hiring|employment",
    "Инвестиции": r"инвестиц\w*|криптовалют\w*|депозит\w*|invest(?:ment|ing)?|crypto(?:currency)?|deposit",
}

REQUESTS = {
    "Запрос кода": (
        r"(?:сообщите|скажите|назовите|продиктуйте|пришлите|отправьте|передайте|введите|"
        r"send|share|tell|give|provide|enter|reply with)\b[^.!?\n]{0,40}\b"
        r"(?:код\w*|парол\w*|otp|pin|code|password)\b"
    ),
    "Перевод денег": (
        r"(?:переведите|отправьте|перечислите|внесите|заплатите|transfer|send|pay|wire)\b"
        r"[^.!?\n]{0,35}\b(?:деньг\w*|средств\w*|сумм\w*|рубл\w*|₽|money|funds|cash|payment|fee)\b"
    ),
    "Переход по ссылке": (
        r"(?:перейдите|нажмите|откройте|click|open|follow|visit)\b"
        r"[^.!?\n]{0,25}(?:ссылк\w*|link\b|https?://\S+|www\.\S+)"
    ),
    "Просьба о тайне": (
        r"никому не (?:говорите|рассказывайте)|держите в тайне|сохраните в тайне|"
        r"keep (?:this|it) secret|don['’]t tell anyone|do not tell anyone"
    ),
    "Срочность": r"срочно|немедленно|незамедлительно|прямо сейчас|в течение \d+ минут|"
                r"urgent(?:ly)?|immediately|right now|within \d+ minutes",
}
NEGATION = re.compile(
    r"(?:не|никогда не|никому не|нельзя|не нужно|не надо|не следует|do not|don['’]t|never|"
    r"must not|should not|not to)\s+(?:\w+\s+){0,2}$", re.I
)


def detect_scenario(text: str) -> str | None:
    found = [name for name, pattern in SCENARIOS.items() if re.search(rf"\b(?:{pattern})\b", text, re.I)]
    return found[0] if len(found) == 1 else None


def detect_indicators(text: str) -> list[Indicator]:
    indicators = []
    for name, pattern in REQUESTS.items():
        for match in re.finditer(rf"\b(?:{pattern})", text, re.I):
            context = text[max(0, match.start() - 50):match.start()]
            if name != "Просьба о тайне" and NEGATION.search(context):
                continue
            indicators.append(Indicator(name=name, fragment=match.group()))
            break
    return indicators
