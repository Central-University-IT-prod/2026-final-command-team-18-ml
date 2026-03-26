from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import List

from .constants import TEST_END, TRAIN_END, VAL_END
from .schemas import CanonicalMention


@dataclass(frozen=True)
class SplitMentions:
    train: List[CanonicalMention]
    val: List[CanonicalMention]
    test: List[CanonicalMention]


def parse_boundary(value: str | None, default: datetime) -> datetime:
    if value is None:
        return default
    parsed = datetime.strptime(value, "%Y-%m-%d")
    return parsed.replace(hour=23, minute=59, second=59)


def split_mentions(
    mentions: List[CanonicalMention],
    train_end: datetime = TRAIN_END,
    val_end: datetime = VAL_END,
    test_end: datetime = TEST_END,
) -> SplitMentions:
    train: List[CanonicalMention] = []
    val: List[CanonicalMention] = []
    test: List[CanonicalMention] = []
    for mention in mentions:
        if mention.is_duplicate:
            continue
        if mention.published_at <= train_end:
            train.append(mention)
        elif mention.published_at <= val_end:
            val.append(mention)
        elif mention.published_at <= test_end:
            test.append(mention)
    return SplitMentions(train=train, val=val, test=test)
