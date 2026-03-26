from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import os
from typing import Dict, List

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from .config import BrandConfig
from .schemas import CanonicalMention
from .utils import cosine_similarity


@dataclass
class RuntimeState:
    dim: int
    event_embeddings: Dict[str, List[np.ndarray]] = field(default_factory=lambda: defaultdict(list))
    event_mentions: Dict[str, List[CanonicalMention]] = field(default_factory=lambda: defaultdict(list))
    _id_counter: int = 0

    def next_event_id(self, brand_id: str) -> str:
        self._id_counter += 1
        return f"{brand_id}-event-{self._id_counter}"


def assign_events(
    mentions: List[CanonicalMention],
    embeddings: np.ndarray,
    config: BrandConfig,
    state: RuntimeState,
) -> None:
    if embeddings.size == 0:
        return
    active = [
        (index, mention, embedding.astype(np.float32))
        for index, (mention, embedding) in enumerate(zip(mentions, embeddings))
        if not mention.is_duplicate and mention.relevance_label == "relevant"
    ]
    if not active:
        return

    active_mentions = [item[1] for item in active]
    active_embeddings = np.vstack([item[2] for item in active]).astype(np.float32)
    labels = _cluster_mentions(active_mentions, active_embeddings)

    cluster_to_indices: Dict[int, List[int]] = defaultdict(list)
    for active_index, label in enumerate(labels):
        cluster_to_indices[int(label)].append(active_index)

    ordered_clusters = sorted(
        cluster_to_indices.values(),
        key=lambda indices: (
            min(active_mentions[index].published_at for index in indices),
            min(active_mentions[index].mention_id for index in indices),
        ),
    )

    state.event_embeddings.clear()
    state.event_mentions.clear()
    for indices in ordered_clusters:
        event_id = state.next_event_id(config.brand_id)
        for cluster_index in indices:
            mention = active_mentions[cluster_index]
            embedding = active_embeddings[cluster_index]
            mention.event_id = event_id
            state.event_embeddings[event_id].append(embedding)
            state.event_mentions[event_id].append(mention)


def _mention_stance(mention: CanonicalMention) -> float:
    return float((mention.p_positive or 0.0) - (mention.p_negative or 0.0))


def _tone_compatibility(left_stance: float, right_stance: float) -> float:
    if abs(left_stance) < 0.15 or abs(right_stance) < 0.15:
        return 1.0
    if left_stance * right_stance >= 0:
        return 1.0
    gap = min(1.0, abs(left_stance - right_stance))
    return max(0.0, 1.0 - gap)


def _cluster_mentions(mentions: List[CanonicalMention], embeddings: np.ndarray) -> np.ndarray:
    if len(mentions) == 1:
        return np.array([0], dtype=int)
    distance_threshold = _cluster_distance_threshold()
    labels = _agglomerative_labels(mentions, embeddings, distance_threshold=distance_threshold)
    labels = _refine_clusters(mentions, embeddings, labels, distance_threshold=distance_threshold)
    return _relabel(labels)


def _cluster_distance_threshold() -> float:
    raw = os.getenv("PROD_PIPELINE_EVENT_CLUSTER_DISTANCE_THRESHOLD", "").strip()
    if not raw:
        return 0.1
    try:
        value = float(raw)
    except ValueError:
        return 0.1
    return min(0.5, max(0.01, value))


def _agglomerative_labels(
    mentions: List[CanonicalMention],
    embeddings: np.ndarray,
    distance_threshold: float,
) -> np.ndarray:
    if len(mentions) == 1:
        return np.array([0], dtype=int)
    distances = _pairwise_distance_matrix(mentions, embeddings)
    model = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="complete",
        distance_threshold=distance_threshold,
    )
    return model.fit_predict(distances)


def _refine_clusters(
    mentions: List[CanonicalMention],
    embeddings: np.ndarray,
    labels: np.ndarray,
    distance_threshold: float,
) -> np.ndarray:
    next_label = int(labels.max()) + 1
    refined = labels.copy()
    for label in sorted(set(labels.tolist())):
        indices = np.where(refined == label)[0]
        if len(indices) <= 1:
            continue
        subset_mentions = [mentions[index] for index in indices]
        subset_embeddings = embeddings[indices]
        cohesion = _cluster_cohesion(subset_embeddings)
        if cohesion >= 0.84 and len(indices) <= 12:
            continue
        tighter_threshold = max(0.06, distance_threshold - 0.03)
        sublabels = _agglomerative_labels(subset_mentions, subset_embeddings, distance_threshold=tighter_threshold)
        if len(set(sublabels.tolist())) <= 1:
            continue
        for sublabel in sorted(set(sublabels.tolist())):
            sub_indices = indices[np.where(sublabels == sublabel)[0]]
            refined[sub_indices] = next_label
            next_label += 1
    return refined


def _pairwise_distance_matrix(mentions: List[CanonicalMention], embeddings: np.ndarray) -> np.ndarray:
    similarities = embeddings @ embeddings.T
    similarities = np.clip(similarities, -1.0, 1.0)
    distances = 1.0 - similarities
    stance = np.array([_mention_stance(mention) for mention in mentions], dtype=np.float32)
    stance_gap = np.abs(stance[:, None] - stance[None, :])
    distances += 0.12 * np.clip(stance_gap, 0.0, 1.0)

    timestamps = np.array([mention.published_at.timestamp() for mention in mentions], dtype=np.float64)
    gap_hours = np.abs(timestamps[:, None] - timestamps[None, :]) / 3600.0
    distances += np.where(gap_hours > 24.0, 0.08, 0.0)
    distances += np.where(gap_hours > 72.0, 0.18, 0.0)

    np.fill_diagonal(distances, 0.0)
    return np.clip(distances, 0.0, 2.0)


def _cluster_cohesion(embeddings: np.ndarray) -> float:
    if len(embeddings) <= 1:
        return 1.0
    centroid = np.mean(embeddings, axis=0)
    similarities = [cosine_similarity(vector, centroid) for vector in embeddings]
    return float(np.mean(similarities))


def _relabel(labels: np.ndarray) -> np.ndarray:
    mapping = {}
    normalized = np.empty_like(labels)
    next_label = 0
    for index, label in enumerate(labels.tolist()):
        if label not in mapping:
            mapping[label] = next_label
            next_label += 1
        normalized[index] = mapping[label]
    return normalized
