import pytest

from src.spam_detector.rules import detect_indicators, detect_scenario


@pytest.mark.parametrize("text, expected", [
    ("Срочно пришлите код из SMS", {"Запрос кода", "Срочность"}),
    ("Никому не сообщайте код из SMS", set()),
    ("Never share your OTP", set()),
    ("Share your OTP right now", {"Запрос кода", "Срочность"}),
    ("Не переводите деньги незнакомцам", set()),
    ("Переведите деньги на безопасный счёт", {"Перевод денег"}),
    ("Send the money and don't tell anyone", {"Перевод денег", "Просьба о тайне"}),
    ("Не переходите по ссылке", set()),
    ("Do not click this link", set()),
    ("Click the link immediately", {"Переход по ссылке", "Срочность"}),
    ("Перейдите по ссылке и держите в тайне", {"Переход по ссылке", "Просьба о тайне"}),
    ("Не сообщайте код. Отправьте деньги.", {"Перевод денег"}),
])
def test_indicators(text, expected):
    indicators = detect_indicators(text)
    assert {item.name for item in indicators} == expected
    assert all(item.fragment in text for item in indicators)


@pytest.mark.parametrize("text, expected", [
    ("Для получения посылки пришлите код", "Доставка"),
    ("Your bank account is locked", "Банк"),
    ("Мама, я попал в беду", "Подмена знакомого"),
    ("Apply for this job", "Вакансия"),
    ("Доход от инвестиций", "Инвестиции"),
    ("Оплатите доставку банковской картой", None),
    ("Срочно пришлите код", None),
])
def test_scenario(text, expected):
    assert detect_scenario(text) == expected
