from __future__ import annotations

import re
from typing import List


CARD_NUMBER_RE = re.compile(r"(?:\d[ -]?){12,19}")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
HANDLE_RE = re.compile(r"@\w+")

PAYMENT_MARKERS = (
    "на карту",
    "карта",
    "донат",
    "донаты",
    "сбербанк",
    "оплата",
    "сбор",
    "помогите оплатить",
)
AD_MARKERS = (
    "для связи",
    "по вопросам рекламы",
    "реклама",
    "связь по поводу рекламы",
    "для связи по вопросам",
    "premium",
)
TMOBILE_MARKERS = ("t-mobile", "t mobile", "т мобайл", "т-мобайл", "tmobile")
SHORT_COMPLAINT_MARKERS = (
    "не грузит",
    "лежит",
    "не работает",
    "капец",
    "жесть",
    "ппц",
)
SARCASM_MARKERS = (
    "ахах",
    "лол",
    "обхахочешься",
    "смешно",
    "ирония",
    "забавно",
)

KNOWN_HEURISTIC_TAGS = (
    "payment_or_donation",
    "ad_or_contact_boilerplate",
    "tmobile_reference",
    "short_or_colloquial",
    "sarcasm_or_irony",
)

ADVERSE_CATEGORY_MARKERS = {
    "outage": (
        "сбой",
        "не работает",
        "недоступ",
        "отказ",
        "проблем",
        "задерж",
        "отключ",
        "лежит",
    ),
    "regulatory_legal": (
        "штраф",
        "суд",
        "иск",
        "расслед",
        "проверк",
        "наруш",
        "обвин",
        "контрреклам",
        "прокурат",
        "фас",
    ),
    "fraud": (
        "мошенн",
        "фрод",
        "скам",
        "обман",
        "краж",
        "выман",
    ),
    "complaints": (
        "жалоб",
        "недоволь",
        "претенз",
        "пострад",
        "утеч",
        "взлом",
    ),
    "sanctions": (
        "санкц",
        "ограничен",
        "запрет",
        "блокиров",
        "замороз",
    ),
    "loss_liability": (
        "убыт",
        "компенсац",
        "ущерб",
        "потер",
        "ликвидац",
        "долг",
        "списан",
    ),
}

SEVERE_ADVERSE_CATEGORIES = (
    "outage",
    "fraud",
    "sanctions",
    "regulatory_legal",
)


def detect_heuristic_tags(normalized_text: str) -> List[str]:
    tags = []
    if CARD_NUMBER_RE.search(normalized_text) or any(marker in normalized_text for marker in PAYMENT_MARKERS):
        tags.append("payment_or_donation")
    if EMAIL_RE.search(normalized_text) or HANDLE_RE.search(normalized_text) or any(marker in normalized_text for marker in AD_MARKERS):
        tags.append("ad_or_contact_boilerplate")
    if any(marker in normalized_text for marker in TMOBILE_MARKERS):
        tags.append("tmobile_reference")
    if len(normalized_text) <= 120 or any(marker in normalized_text for marker in SHORT_COMPLAINT_MARKERS):
        tags.append("short_or_colloquial")
    if any(marker in normalized_text for marker in SARCASM_MARKERS):
        tags.append("sarcasm_or_irony")
    return sorted(set(tags))


def _count_markers(normalized_text: str, markers: tuple[str, ...]) -> int:
    return sum(normalized_text.count(marker) for marker in markers if marker)


def extract_adverse_signal_features(normalized_title: str, normalized_text: str) -> dict:
    full_text_counts = {}
    headline_counts = {}
    for category, markers in ADVERSE_CATEGORY_MARKERS.items():
        full_text_counts[category] = _count_markers(normalized_text, markers)
        headline_counts[category] = _count_markers(normalized_title, markers)
    categories = sorted([category for category, count in full_text_counts.items() if count > 0])
    headline_categories = sorted([category for category, count in headline_counts.items() if count > 0])
    return {
        "adverse_categories": categories,
        "headline_adverse_categories": headline_categories,
        "adverse_category_counts": full_text_counts,
        "headline_adverse_category_counts": headline_counts,
        "adverse_hit_count": int(sum(full_text_counts.values())),
        "headline_adverse_hit_count": int(sum(headline_counts.values())),
        "severe_adverse_hit": bool(any(category in SEVERE_ADVERSE_CATEGORIES for category in categories)),
    }
