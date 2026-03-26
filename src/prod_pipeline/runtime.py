from __future__ import annotations

from typing import List

import numpy as np

from .schemas import CanonicalMention


def near_deduplicate(mentions: List[CanonicalMention], embeddings: np.ndarray, similarity_threshold: float = 0.985) -> int:
    # Duplicate suppression is intentionally disabled in the online path.
    return 0
