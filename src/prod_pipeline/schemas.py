from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Dict, List, Optional


@dataclass
class CanonicalMention:
    mention_id: str
    brand_id: str
    published_at: datetime
    raw_row_id: int
    title: str
    text: str
    final_text: str
    normalized_text: str
    source_type: str
    message_type: str
    source_url: str
    normalized_url: str
    message_hash: str
    weak_relevance_label: Optional[str] = None
    weak_sentiment_label: Optional[str] = None
    alias_hits: List[str] = field(default_factory=list)
    exclusion_hits: List[str] = field(default_factory=list)
    heuristic_tags: List[str] = field(default_factory=list)
    normalized_title: str = ""
    adverse_categories: List[str] = field(default_factory=list)
    headline_adverse_categories: List[str] = field(default_factory=list)
    adverse_category_counts: Dict[str, int] = field(default_factory=dict)
    headline_adverse_category_counts: Dict[str, int] = field(default_factory=dict)
    tone_guard_applied: bool = False
    tone_guard_reason: Optional[str] = None
    exact_duplicate_of: Optional[str] = None
    near_duplicate_of: Optional[str] = None
    relevance_score: Optional[float] = None
    relevance_label: Optional[str] = None
    sentiment_label: Optional[str] = None
    p_negative: Optional[float] = None
    p_neutral: Optional[float] = None
    p_positive: Optional[float] = None
    brand_similarity: Optional[float] = None
    event_id: Optional[str] = None

    @property
    def is_duplicate(self) -> bool:
        return self.exact_duplicate_of is not None or self.near_duplicate_of is not None

    @property
    def duplicate_of(self) -> Optional[str]:
        return self.exact_duplicate_of or self.near_duplicate_of

    def to_json_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["published_at"] = self.published_at.isoformat()
        data["is_duplicate"] = self.is_duplicate
        data["duplicate_of"] = self.duplicate_of
        return data
