from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import warnings

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from .heuristics import ADVERSE_CATEGORY_MARKERS, KNOWN_HEURISTIC_TAGS, SEVERE_ADVERSE_CATEGORIES
from .logging_utils import get_logger
from .schemas import CanonicalMention

logger = get_logger("modeling")

MODEL_FAMILIES = ("logistic", "catboost")
CATBOOST_PRESETS = ("small", "medium", "regularized")
DEFAULT_FEATURE_BLOCK = "E+A+B"
FEATURE_BLOCKS = ("E", "E+A", "E+A+B")


@dataclass(frozen=True)
class FeatureBlockSpec:
    include_aux: bool
    include_tone_signals: bool


@dataclass(frozen=True)
class CatBoostFeatures:
    rows: List[List[object]]
    feature_names: tuple[str, ...]
    cat_feature_names: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.rows)

    def as_pool(self, labels=None):
        from catboost import Pool

        kwargs = {
            "data": self.rows,
            "feature_names": list(self.feature_names),
            "cat_features": list(self.cat_feature_names),
        }
        if labels is not None:
            kwargs["label"] = labels
        return Pool(**kwargs)


FEATURE_BLOCK_SPECS = {
    "E": FeatureBlockSpec(include_aux=False, include_tone_signals=False),
    "E+A": FeatureBlockSpec(include_aux=True, include_tone_signals=False),
    "E+A+B": FeatureBlockSpec(include_aux=True, include_tone_signals=True),
}


def feature_block_spec(feature_block: str) -> FeatureBlockSpec:
    if feature_block not in FEATURE_BLOCK_SPECS:
        raise ValueError(f"Unsupported feature block: {feature_block}")
    return FEATURE_BLOCK_SPECS[feature_block]


ADVERSE_CATEGORY_NAMES = tuple(ADVERSE_CATEGORY_MARKERS.keys())


def _tone_signal_feature_dict(mention: CanonicalMention) -> dict:
    payload = {
        "adverse_hit_count": int(sum(int(value) for value in mention.adverse_category_counts.values())),
        "headline_adverse_hit_count": int(sum(int(value) for value in mention.headline_adverse_category_counts.values())),
        "headline_adverse_hit_flag": int(bool(mention.headline_adverse_categories)),
        "severe_adverse_hit_flag": int(any(category in SEVERE_ADVERSE_CATEGORIES for category in mention.adverse_categories)),
    }
    tags = set(mention.heuristic_tags)
    for tag in KNOWN_HEURISTIC_TAGS:
        payload[f"heuristic_tag={tag}"] = int(tag in tags)
    for category in ADVERSE_CATEGORY_NAMES:
        payload[f"adverse_full_count={category}"] = int(mention.adverse_category_counts.get(category, 0))
        payload[f"adverse_title_count={category}"] = int(mention.headline_adverse_category_counts.get(category, 0))
        payload[f"adverse_hit={category}"] = int(category in mention.adverse_categories)
        payload[f"headline_adverse_hit={category}"] = int(category in mention.headline_adverse_categories)
    return payload


def _base_feature_dict(mention: CanonicalMention, *, include_tone_signals: bool) -> dict:
    payload = {
        "alias_hit_count": len(mention.alias_hits),
        "exclusion_hit_flag": int(bool(mention.exclusion_hits)),
        f"source_type={mention.source_type or 'unknown'}": 1,
        f"message_type={mention.message_type or 'unknown'}": 1,
    }
    if include_tone_signals:
        payload.update(_tone_signal_feature_dict(mention))
    return payload


def build_feature_dicts(mentions: List[CanonicalMention], feature_block: str) -> List[dict]:
    spec = feature_block_spec(feature_block)
    if not spec.include_aux:
        return [{} for _ in mentions]
    return [_base_feature_dict(mention, include_tone_signals=spec.include_tone_signals) for mention in mentions]


def fit_aux_vectorizer(mentions: List[CanonicalMention], feature_block: str) -> tuple[Optional[DictVectorizer], np.ndarray]:
    spec = feature_block_spec(feature_block)
    if not spec.include_aux:
        return None, np.empty((len(mentions), 0), dtype=np.float32)
    vectorizer = DictVectorizer(sparse=False)
    aux = vectorizer.fit_transform(build_feature_dicts(mentions, feature_block=feature_block)).astype(np.float32)
    return vectorizer, aux


def transform_aux_features(
    vectorizer: Optional[DictVectorizer],
    mentions: List[CanonicalMention],
    feature_block: str,
) -> np.ndarray:
    spec = feature_block_spec(feature_block)
    if not spec.include_aux or vectorizer is None:
        return np.empty((len(mentions), 0), dtype=np.float32)
    if not mentions:
        return np.empty((0, len(vectorizer.feature_names_)), dtype=np.float32)
    return vectorizer.transform(build_feature_dicts(mentions, feature_block=feature_block)).astype(np.float32)


def combine_features(embeddings: np.ndarray, aux: np.ndarray) -> np.ndarray:
    if aux.size == 0:
        return embeddings.astype(np.float32, copy=False)
    return np.hstack([embeddings.astype(np.float32, copy=False), aux.astype(np.float32, copy=False)]).astype(np.float32, copy=False)


def build_catboost_frame(
    mentions: List[CanonicalMention],
    embeddings: np.ndarray,
    feature_block: str,
) -> tuple[CatBoostFeatures, list[str]]:
    spec = feature_block_spec(feature_block)
    feature_names = [f"emb_{index}" for index in range(embeddings.shape[1])]
    rows: List[List[object]] = [list(row.astype(np.float32, copy=False)) for row in embeddings]
    if not spec.include_aux:
        return CatBoostFeatures(rows=rows, feature_names=tuple(feature_names), cat_feature_names=()), []

    feature_names.extend(["alias_hit_count", "exclusion_hit_flag"])
    for row, mention in zip(rows, mentions):
        row.extend([int(len(mention.alias_hits)), int(bool(mention.exclusion_hits))])

    if spec.include_tone_signals:
        numeric_feature_names = [
            "adverse_hit_count",
            "headline_adverse_hit_count",
            "headline_adverse_hit_flag",
            "severe_adverse_hit_flag",
        ]
        numeric_feature_names.extend([f"heuristic_tag={tag}" for tag in KNOWN_HEURISTIC_TAGS])
        for category in ADVERSE_CATEGORY_NAMES:
            numeric_feature_names.extend(
                [
                    f"adverse_full_count={category}",
                    f"adverse_title_count={category}",
                    f"adverse_hit={category}",
                    f"headline_adverse_hit={category}",
                ]
            )
        feature_names.extend(numeric_feature_names)
        for row, mention in zip(rows, mentions):
            features = _tone_signal_feature_dict(mention)
            row.extend([features[name] for name in numeric_feature_names])

    feature_names.extend(["source_type", "message_type"])
    for row, mention in zip(rows, mentions):
        row.extend([mention.source_type or "unknown", mention.message_type or "unknown"])

    cat_feature_names = ("source_type", "message_type")
    return (
        CatBoostFeatures(
            rows=rows,
            feature_names=tuple(feature_names),
            cat_feature_names=cat_feature_names,
        ),
        list(cat_feature_names),
    )


@dataclass
class ConstantProbabilityModel:
    classes_: np.ndarray
    constant_proba: np.ndarray

    def predict_proba(self, features) -> np.ndarray:
        n_rows = len(features)
        return np.tile(self.constant_proba, (n_rows, 1))


def _normalize_probabilities(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-9, 1.0)
    if clipped.ndim == 1:
        clipped = clipped.reshape(-1, 1)
    row_sums = clipped.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    return clipped / row_sums


def _align_probabilities(
    probabilities: np.ndarray,
    source_classes: Sequence[object],
    target_classes: Sequence[object],
) -> np.ndarray:
    aligned = np.zeros((probabilities.shape[0], len(target_classes)), dtype=np.float64)
    source_to_index = {value: index for index, value in enumerate(source_classes)}
    for target_index, label in enumerate(target_classes):
        if label in source_to_index:
            aligned[:, target_index] = probabilities[:, source_to_index[label]]
    return _normalize_probabilities(aligned)


def _fit_binary_probability_calibrator(raw_positive_probabilities: np.ndarray, labels: np.ndarray):
    if len(labels) == 0 or len(set(labels.tolist())) < 2:
        return None
    calibrator = LogisticRegression(max_iter=1000, class_weight="balanced")
    calibrator.fit(raw_positive_probabilities.reshape(-1, 1), labels)
    return calibrator


def _fit_multiclass_probability_calibrator(raw_probabilities: np.ndarray, labels: np.ndarray, classes: np.ndarray):
    if len(labels) == 0 or len(set(labels.tolist())) < 2:
        return None
    if set(labels.tolist()) != set(classes.tolist()):
        return None
    calibrator = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
    )
    calibrator.fit(raw_probabilities, labels)
    return calibrator


@dataclass
class ModelArtifact:
    family: str
    task: str
    estimator: object
    classes_: np.ndarray
    calibrator: Optional[object] = None
    cat_feature_names: tuple[str, ...] = ()
    feature_names: tuple[str, ...] = ()

    def predict_proba(self, features) -> np.ndarray:
        raw_features = features
        if self.family == "catboost":
            from catboost import Pool

            if isinstance(features, CatBoostFeatures):
                raw_features = features.as_pool()
            elif not isinstance(features, Pool):
                feature_names = tuple(getattr(self.estimator, "feature_names_", ())) or tuple(getattr(self, "feature_names", ()))
                cat_feature_names = tuple(getattr(self, "cat_feature_names", ()))
                raw_features = Pool(
                    data=features,
                    feature_names=list(feature_names) if feature_names else None,
                    cat_features=list(cat_feature_names) if cat_feature_names else None,
                )
        raw = np.asarray(self.estimator.predict_proba(raw_features), dtype=np.float64)
        source_classes = np.asarray(getattr(self.estimator, "classes_", self.classes_))
        raw = _align_probabilities(raw, source_classes, self.classes_)
        if self.calibrator is None:
            return raw
        if self.task == "binary":
            positive_index = list(self.classes_).index(1)
            positive = self.calibrator.predict_proba(raw[:, positive_index].reshape(-1, 1))[:, 1]
            return np.column_stack([1.0 - positive, positive])
        calibrated = self.calibrator.predict_proba(raw)
        return _align_probabilities(calibrated, self.calibrator.classes_, self.classes_)


@dataclass
class TrainedModels:
    feature_block: str
    aux_vectorizer: Optional[DictVectorizer]
    relevance_model: ModelArtifact
    sentiment_model: ModelArtifact
    metadata: Dict[str, object]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "TrainedModels":
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            models = joblib.load(path)
        seen_warnings = set()
        for warning in caught:
            if issubclass(warning.category, InconsistentVersionWarning):
                message = str(warning.message).splitlines()[0]
                warning_key = (warning.category.__name__, message)
                if warning_key in seen_warnings:
                    continue
                seen_warnings.add(warning_key)
                logger.warning(
                    "artifact_version_warning path=%s category=%s message=%s",
                    str(path),
                    warning.category.__name__,
                    message,
                )
        return models

    def build_features(self, mentions: List[CanonicalMention], embeddings: np.ndarray, family: str):
        if family == "catboost":
            frame, _ = build_catboost_frame(mentions, embeddings, feature_block=self.feature_block)
            return frame
        aux = transform_aux_features(self.aux_vectorizer, mentions, feature_block=self.feature_block)
        return combine_features(embeddings, aux)


def determine_relevance_threshold(model: ModelArtifact, features, gold_labels: np.ndarray, min_precision: float = 0.90) -> float:
    if len(gold_labels) == 0:
        return 0.5
    probabilities = model.predict_proba(features)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(gold_labels, probabilities)
    best_threshold = 0.5
    best_recall = -1.0
    for precision, recall, threshold in zip(precisions[:-1], recalls[:-1], thresholds):
        if precision >= min_precision and recall > best_recall:
            best_threshold = float(threshold)
            best_recall = float(recall)
    return best_threshold


def recall_at_precision(probabilities: np.ndarray, labels: np.ndarray, min_precision: float = 0.90) -> float:
    if len(labels) == 0:
        return 0.0
    precisions, recalls, _ = precision_recall_curve(labels, probabilities)
    candidates = [float(recall) for precision, recall in zip(precisions[:-1], recalls[:-1]) if precision >= min_precision]
    return max(candidates, default=0.0)


def compute_binary_calibration(probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Dict[str, object]:
    if len(labels) == 0:
        return {}
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bucket_rows = []
    ece = 0.0
    for start, end in zip(bins[:-1], bins[1:]):
        if end == 1.0:
            mask = (probabilities >= start) & (probabilities <= end)
        else:
            mask = (probabilities >= start) & (probabilities < end)
        if not np.any(mask):
            continue
        bucket_confidence = float(np.mean(probabilities[mask]))
        bucket_accuracy = float(np.mean(labels[mask]))
        bucket_weight = float(np.mean(mask))
        ece += abs(bucket_confidence - bucket_accuracy) * bucket_weight
        bucket_rows.append(
            {
                "bin_start": float(start),
                "bin_end": float(end),
                "count": int(np.sum(mask)),
                "mean_confidence": bucket_confidence,
                "empirical_positive_rate": bucket_accuracy,
            }
        )
    return {
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "ece": float(ece),
        "bins": bucket_rows,
    }


def _constant_binary_artifact(labels: np.ndarray) -> ModelArtifact:
    positive = float(labels[0]) if len(labels) else 0.0
    if positive == 1.0:
        model = ConstantProbabilityModel(classes_=np.array([0, 1]), constant_proba=np.array([0.0, 1.0]))
    else:
        model = ConstantProbabilityModel(classes_=np.array([0, 1]), constant_proba=np.array([1.0, 0.0]))
    return ModelArtifact(family="constant", task="binary", estimator=model, classes_=np.array([0, 1]))


def _constant_multiclass_artifact(labels: np.ndarray) -> ModelArtifact:
    classes = np.array(["negative", "neutral", "positive"])
    constant = np.zeros(len(classes), dtype=np.float64)
    if len(labels):
        constant[list(classes).index(labels[0])] = 1.0
    else:
        constant[list(classes).index("neutral")] = 1.0
    model = ConstantProbabilityModel(classes_=classes, constant_proba=constant)
    return ModelArtifact(family="constant", task="multiclass", estimator=model, classes_=classes)


def _min_class_count(labels: np.ndarray) -> int:
    if len(labels) == 0:
        return 0
    _, counts = np.unique(labels, return_counts=True)
    return int(np.min(counts))


def _catboost_params(task: str, preset: str, *, random_seed: int, verbose=False) -> Dict[str, object]:
    if preset not in CATBOOST_PRESETS:
        raise ValueError(f"Unsupported CatBoost preset: {preset}")
    common = {
        "random_seed": int(random_seed),
        "allow_writing_files": False,
        "verbose": verbose,
        "thread_count": -1,
        "auto_class_weights": "Balanced",
    }
    if task == "binary":
        params = {
            "loss_function": "Logloss",
            "eval_metric": "PRAUC",
        }
    else:
        params = {
            "loss_function": "MultiClass",
            "eval_metric": "TotalF1:average=Macro",
        }
    preset_overrides = {
        "small": {"iterations": 250, "depth": 6, "learning_rate": 0.08, "l2_leaf_reg": 6.0},
        "medium": {"iterations": 500, "depth": 8, "learning_rate": 0.06, "l2_leaf_reg": 8.0},
        "regularized": {"iterations": 650, "depth": 6, "learning_rate": 0.04, "l2_leaf_reg": 14.0},
    }
    params.update(common)
    params.update(preset_overrides[preset])
    return params


def _fit_binary_model(
    train_features,
    train_labels: np.ndarray,
    model_family: str,
    val_features=None,
    val_labels: Optional[np.ndarray] = None,
    cat_feature_names: Sequence[str] = (),
    catboost_preset: str = "medium",
    random_seed: int = 42,
    catboost_verbose=False,
) -> ModelArtifact:
    if len(set(train_labels.tolist())) < 2:
        return _constant_binary_artifact(train_labels)
    if model_family == "logistic":
        estimator = LogisticRegression(max_iter=1000, class_weight="balanced")
        min_count = _min_class_count(train_labels)
        if min_count >= 2:
            model = CalibratedClassifierCV(estimator, cv=min(3, min_count), method="sigmoid")
            model.fit(train_features, train_labels)
            estimator = model
        else:
            estimator.fit(train_features, train_labels)
        return ModelArtifact(family="logistic", task="binary", estimator=estimator, classes_=np.array([0, 1]))
    if model_family == "catboost":
        from catboost import CatBoostClassifier, Pool

        estimator = CatBoostClassifier(
            **_catboost_params(
                "binary",
                catboost_preset,
                random_seed=random_seed,
                verbose=catboost_verbose,
            )
        )
        train_pool = train_features.as_pool(train_labels) if isinstance(train_features, CatBoostFeatures) else Pool(train_features, label=train_labels, cat_features=list(cat_feature_names))
        fit_kwargs = {}
        if val_features is not None and val_labels is not None and len(val_labels) > 0:
            fit_kwargs["eval_set"] = val_features.as_pool(val_labels) if isinstance(val_features, CatBoostFeatures) else Pool(val_features, label=val_labels, cat_features=list(cat_feature_names))
            fit_kwargs["use_best_model"] = True
            fit_kwargs["early_stopping_rounds"] = 50
        estimator.fit(train_pool, **fit_kwargs)
        calibrator = None
        if val_features is not None and val_labels is not None and len(set(val_labels.tolist())) >= 2:
            raw_source = val_features.as_pool() if isinstance(val_features, CatBoostFeatures) else val_features
            raw = np.asarray(estimator.predict_proba(raw_source), dtype=np.float64)[:, 1]
            calibrator = _fit_binary_probability_calibrator(raw, val_labels)
        return ModelArtifact(
            family="catboost",
            task="binary",
            estimator=estimator,
            classes_=np.array([0, 1]),
            calibrator=calibrator,
            cat_feature_names=tuple(cat_feature_names),
            feature_names=tuple(getattr(train_features, "feature_names", ())),
        )
    raise ValueError(f"Unsupported relevance model family: {model_family}")


def _fit_multiclass_model(
    train_features,
    train_labels: np.ndarray,
    model_family: str,
    val_features=None,
    val_labels: Optional[np.ndarray] = None,
    cat_feature_names: Sequence[str] = (),
    catboost_preset: str = "medium",
    random_seed: int = 42,
    catboost_verbose=False,
) -> ModelArtifact:
    classes = np.array(["negative", "neutral", "positive"])
    unique = sorted(set(train_labels.tolist()))
    if len(unique) < 2:
        return _constant_multiclass_artifact(train_labels)
    if model_family == "logistic":
        estimator = LogisticRegression(max_iter=1000, class_weight="balanced")
        min_count = _min_class_count(train_labels)
        if min_count >= 2:
            model = CalibratedClassifierCV(estimator, cv=min(3, min_count), method="sigmoid")
            model.fit(train_features, train_labels)
            estimator = model
        else:
            estimator.fit(train_features, train_labels)
        return ModelArtifact(family="logistic", task="multiclass", estimator=estimator, classes_=classes)
    if model_family == "catboost":
        from catboost import CatBoostClassifier, Pool

        estimator = CatBoostClassifier(
            **_catboost_params(
                "multiclass",
                catboost_preset,
                random_seed=random_seed,
                verbose=catboost_verbose,
            )
        )
        train_pool = train_features.as_pool(train_labels) if isinstance(train_features, CatBoostFeatures) else Pool(train_features, label=train_labels, cat_features=list(cat_feature_names))
        fit_kwargs = {}
        if val_features is not None and val_labels is not None and len(val_labels) > 0:
            fit_kwargs["eval_set"] = val_features.as_pool(val_labels) if isinstance(val_features, CatBoostFeatures) else Pool(val_features, label=val_labels, cat_features=list(cat_feature_names))
            fit_kwargs["use_best_model"] = True
            fit_kwargs["early_stopping_rounds"] = 50
        estimator.fit(train_pool, **fit_kwargs)
        calibrator = None
        if val_features is not None and val_labels is not None and len(set(val_labels.tolist())) >= 2:
            raw_source = val_features.as_pool() if isinstance(val_features, CatBoostFeatures) else val_features
            raw = np.asarray(estimator.predict_proba(raw_source), dtype=np.float64)
            calibrator = _fit_multiclass_probability_calibrator(raw, val_labels, classes=classes)
        return ModelArtifact(
            family="catboost",
            task="multiclass",
            estimator=estimator,
            classes_=classes,
            calibrator=calibrator,
            cat_feature_names=tuple(cat_feature_names),
            feature_names=tuple(getattr(train_features, "feature_names", ())),
        )
    raise ValueError(f"Unsupported sentiment model family: {model_family}")


def _select_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    optimize: str,
    precision_floor: Optional[float] = None,
    recall_floor: Optional[float] = None,
    beta: float = 1.0,
) -> tuple[float, Dict[str, float]]:
    if len(labels) == 0 or len(set(labels.tolist())) < 2:
        return 0.5, {
            "threshold": 0.5,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "f_beta": 0.0,
            "selection_mode": "default",
        }
    precisions, recalls, thresholds = precision_recall_curve(labels, scores)
    candidates = []
    for precision, recall, threshold in zip(precisions[:-1], recalls[:-1], thresholds):
        precision_value = float(precision)
        recall_value = float(recall)
        f1_value = 0.0 if precision_value + recall_value == 0 else (2.0 * precision_value * recall_value) / (precision_value + recall_value)
        beta_sq = beta * beta
        f_beta = 0.0 if (beta_sq * precision_value + recall_value) == 0 else ((1 + beta_sq) * precision_value * recall_value) / ((beta_sq * precision_value) + recall_value)
        meets_precision = precision_floor is None or precision_value >= precision_floor
        meets_recall = recall_floor is None or recall_value >= recall_floor
        candidates.append(
            {
                "threshold": float(threshold),
                "precision": precision_value,
                "recall": recall_value,
                "f1": float(f1_value),
                "f_beta": float(f_beta),
                "meets_precision": meets_precision,
                "meets_recall": meets_recall,
            }
        )
    eligible = [item for item in candidates if item["meets_precision"] and item["meets_recall"]]
    if optimize == "negative":
        ranked = sorted(eligible, key=lambda item: (item["f_beta"], item["recall"], item["precision"], -item["threshold"]), reverse=True)
    else:
        ranked = sorted(eligible, key=lambda item: (item["precision"], item["f1"], item["recall"], -item["threshold"]), reverse=True)
    if not ranked:
        ranked = sorted(candidates, key=lambda item: (item["f1"], item["recall"], item["precision"], -item["threshold"]), reverse=True)
        selection_mode = "fallback-f1"
    else:
        selection_mode = "constraint-optimized"
    best = ranked[0]
    return float(best["threshold"]), {
        "threshold": float(best["threshold"]),
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "f1": float(best["f1"]),
        "f_beta": float(best["f_beta"]),
        "selection_mode": selection_mode,
    }


def determine_sentiment_thresholds(probabilities: np.ndarray, classes: Sequence[str], labels: np.ndarray) -> Dict[str, object]:
    class_to_index = {label: index for index, label in enumerate(classes)}
    negative_scores = probabilities[:, class_to_index["negative"]]
    positive_scores = probabilities[:, class_to_index["positive"]]
    negative_labels = np.array([1 if value == "negative" else 0 for value in labels], dtype=np.int32)
    positive_labels = np.array([1 if value == "positive" else 0 for value in labels], dtype=np.int32)
    negative_threshold, negative_summary = _select_threshold(
        negative_scores,
        negative_labels,
        optimize="negative",
        precision_floor=0.70,
        beta=2.0,
    )
    positive_threshold, positive_summary = _select_threshold(
        positive_scores,
        positive_labels,
        optimize="positive",
        recall_floor=0.50,
        beta=1.0,
    )
    return {
        "negative": float(negative_threshold),
        "positive": float(positive_threshold),
        "selection_version": "tone-threshold-v1",
        "negative_summary": negative_summary,
        "positive_summary": positive_summary,
    }


def _canonical_sentiment_training_key(mention: CanonicalMention) -> str:
    return mention.normalized_text or mention.final_text.strip().lower()


def _tone_conflict_record(split_name: str, group: List[CanonicalMention], reason: str) -> Dict[str, object]:
    ordered = sorted(group, key=lambda item: (item.published_at, item.mention_id))
    sample = ordered[0]
    return {
        "split": split_name,
        "reason": reason,
        "group_size": len(group),
        "mention_ids": [item.mention_id for item in ordered],
        "relevance_labels": sorted({item.weak_relevance_label or "missing" for item in ordered}),
        "sentiment_labels": sorted({item.weak_sentiment_label or "missing" for item in ordered}),
        "source_types": sorted({item.source_type or "unknown" for item in ordered}),
        "message_types": sorted({item.message_type or "unknown" for item in ordered}),
        "text_preview": sample.final_text[:400],
    }


def _resolve_tone_training_mentions(mentions: List[CanonicalMention], *, split_name: str) -> tuple[List[CanonicalMention], List[Dict[str, object]], Dict[str, int]]:
    grouped: Dict[str, List[CanonicalMention]] = {}
    for mention in mentions:
        if mention.weak_sentiment_label not in {"negative", "neutral", "positive"}:
            continue
        if mention.weak_relevance_label not in {"relevant", "irrelevant"}:
            continue
        key = _canonical_sentiment_training_key(mention)
        grouped.setdefault(key, []).append(mention)

    kept: List[CanonicalMention] = []
    conflicts: List[Dict[str, object]] = []
    stats = {
        "candidate_rows": 0,
        "kept_rows": 0,
        "dropped_irrelevant_only_groups": 0,
        "dropped_conflict_groups": 0,
        "relevance_conflict_groups": 0,
    }
    for group in grouped.values():
        stats["candidate_rows"] += len(group)
        relevance_labels = {item.weak_relevance_label for item in group}
        relevant_group = [item for item in group if item.weak_relevance_label == "relevant"]
        if not relevant_group:
            stats["dropped_irrelevant_only_groups"] += 1
            continue
        if len(relevance_labels) > 1:
            stats["relevance_conflict_groups"] += 1
        tone_labels = {item.weak_sentiment_label for item in relevant_group}
        if len(tone_labels) > 1:
            conflicts.append(_tone_conflict_record(split_name, group, reason="mixed_tone_labels"))
            stats["dropped_conflict_groups"] += 1
            continue
        canonical = sorted(relevant_group, key=lambda item: (item.published_at, item.mention_id))[0]
        kept.append(canonical)
    stats["kept_rows"] = len(kept)
    kept.sort(key=lambda item: (item.published_at, item.mention_id))
    return kept, conflicts, stats


def _classify_sentiment(
    metadata: Dict[str, object],
    negative: float,
    neutral: float,
    positive: float,
    mention: Optional[CanonicalMention] = None,
) -> tuple[str, bool, Optional[str]]:
    label = max(
        [("negative", negative), ("neutral", neutral), ("positive", positive)],
        key=lambda item: item[1],
    )[0]
    thresholds = metadata.get("sentiment_thresholds")
    if isinstance(thresholds, dict):
        negative_threshold = float(thresholds.get("negative", 0.5))
        positive_threshold = float(thresholds.get("positive", 0.5))
        if negative >= negative_threshold:
            label = "negative"
        elif positive >= positive_threshold:
            label = "positive"
        else:
            label = "neutral"
    guard_applied = False
    guard_reason = None
    if mention is not None and label == "positive":
        adverse_hit_count = int(sum(int(value) for value in mention.adverse_category_counts.values()))
        margin = float(positive - negative)
        severe_hit = any(category in SEVERE_ADVERSE_CATEGORIES for category in mention.adverse_categories)
        if adverse_hit_count >= 1 and margin < 0.20:
            if severe_hit and negative >= 0.25:
                label = "negative"
                guard_reason = "severe_adverse_positive_override"
            else:
                label = "neutral"
                guard_reason = "adverse_positive_block"
            guard_applied = True
    return label, guard_applied, guard_reason


def fit_models(
    train_mentions: List[CanonicalMention],
    val_mentions: List[CanonicalMention],
    train_embeddings: np.ndarray,
    val_embeddings: np.ndarray,
    encoder_name: str,
    *,
    feature_block: str = DEFAULT_FEATURE_BLOCK,
    relevance_model_family: str = "logistic",
    sentiment_model_family: str = "logistic",
    relevance_catboost_preset: str = "medium",
    sentiment_catboost_preset: str = "medium",
    random_seed: int = 42,
    catboost_verbose=False,
) -> tuple[TrainedModels, List[Dict[str, object]]]:
    relevance_train = [mention for mention in train_mentions if mention.weak_relevance_label in {"relevant", "irrelevant"}]
    relevance_val = [mention for mention in val_mentions if mention.weak_relevance_label in {"relevant", "irrelevant"}]
    sentiment_train, train_conflicts, train_sentiment_stats = _resolve_tone_training_mentions(train_mentions, split_name="train")
    sentiment_val, val_conflicts, val_sentiment_stats = _resolve_tone_training_mentions(val_mentions, split_name="val")
    if len({mention.weak_relevance_label for mention in relevance_train}) < 2:
        raise ValueError("Relevance training split must contain both relevant and irrelevant labels.")
    if len({mention.weak_relevance_label for mention in relevance_val}) < 2:
        raise ValueError("Relevance validation split must contain both relevant and irrelevant labels.")
    if len({mention.weak_sentiment_label for mention in sentiment_train}) < 2:
        raise ValueError("Tone training split must contain at least two sentiment classes after cleanup.")
    if sentiment_val and len({mention.weak_sentiment_label for mention in sentiment_val}) < 2:
        raise ValueError("Tone validation split must contain at least two sentiment classes after cleanup.")

    train_index = {mention.mention_id: index for index, mention in enumerate(train_mentions)}
    val_index = {mention.mention_id: index for index, mention in enumerate(val_mentions)}

    fitting_mentions = train_mentions or val_mentions
    if not fitting_mentions:
        raise ValueError("No mentions available for training.")
    aux_vectorizer, _ = fit_aux_vectorizer(fitting_mentions, feature_block=feature_block)

    relevance_train_indices = [train_index[item.mention_id] for item in relevance_train]
    relevance_val_indices = [val_index[item.mention_id] for item in relevance_val]
    relevance_train_labels = np.array([1 if item.weak_relevance_label == "relevant" else 0 for item in relevance_train])
    relevance_val_labels = np.array([1 if item.weak_relevance_label == "relevant" else 0 for item in relevance_val])
    train_relevance_mentions = [train_mentions[index] for index in relevance_train_indices]
    val_relevance_mentions = [val_mentions[index] for index in relevance_val_indices]
    train_relevance_embeddings = train_embeddings[relevance_train_indices]
    val_relevance_embeddings = val_embeddings[relevance_val_indices]
    train_relevance_features, relevance_cat_features = _build_training_features(
        train_relevance_mentions,
        train_relevance_embeddings,
        feature_block=feature_block,
        model_family=relevance_model_family,
        aux_vectorizer=aux_vectorizer,
    )
    val_relevance_features, _ = _build_training_features(
        val_relevance_mentions,
        val_relevance_embeddings,
        feature_block=feature_block,
        model_family=relevance_model_family,
        aux_vectorizer=aux_vectorizer,
    )
    print(
        f"[fit] relevance head: family={relevance_model_family} "
        f"train={len(relevance_train_labels)} val={len(relevance_val_labels)}",
        flush=True,
    )
    relevance_model = _fit_binary_model(
        train_relevance_features,
        relevance_train_labels,
        model_family=relevance_model_family,
        val_features=val_relevance_features,
        val_labels=relevance_val_labels,
        cat_feature_names=relevance_cat_features,
        catboost_preset=relevance_catboost_preset,
        random_seed=random_seed,
        catboost_verbose=catboost_verbose,
    )
    threshold_features = val_relevance_features if len(relevance_val_labels) else train_relevance_features
    threshold_labels = relevance_val_labels if len(relevance_val_labels) else relevance_train_labels
    relevance_threshold = determine_relevance_threshold(relevance_model, threshold_features, threshold_labels)

    sentiment_train_indices = [train_index[item.mention_id] for item in sentiment_train]
    sentiment_val_indices = [val_index[item.mention_id] for item in sentiment_val]
    sentiment_train_mentions = [train_mentions[index] for index in sentiment_train_indices]
    sentiment_val_mentions = [val_mentions[index] for index in sentiment_val_indices]
    sentiment_train_embeddings = train_embeddings[sentiment_train_indices]
    sentiment_val_embeddings = val_embeddings[sentiment_val_indices] if sentiment_val_indices else np.empty((0, val_embeddings.shape[1]), dtype=np.float32)
    sentiment_train_labels = np.array([item.weak_sentiment_label for item in sentiment_train])
    sentiment_val_labels = np.array([item.weak_sentiment_label for item in sentiment_val])
    train_sentiment_features, sentiment_cat_features = _build_training_features(
        sentiment_train_mentions,
        sentiment_train_embeddings,
        feature_block=feature_block,
        model_family=sentiment_model_family,
        aux_vectorizer=aux_vectorizer,
    )
    val_sentiment_features, _ = _build_training_features(
        sentiment_val_mentions,
        sentiment_val_embeddings,
        feature_block=feature_block,
        model_family=sentiment_model_family,
        aux_vectorizer=aux_vectorizer,
    )
    print(
        f"[fit] tone head: family={sentiment_model_family} "
        f"train={len(sentiment_train_labels)} val={len(sentiment_val_labels)} "
        f"clean_train={train_sentiment_stats['kept_rows']} clean_val={val_sentiment_stats['kept_rows']}",
        flush=True,
    )
    sentiment_model = _fit_multiclass_model(
        train_sentiment_features,
        sentiment_train_labels,
        model_family=sentiment_model_family,
        val_features=val_sentiment_features if len(sentiment_val_labels) else None,
        val_labels=sentiment_val_labels if len(sentiment_val_labels) else None,
        cat_feature_names=sentiment_cat_features,
        catboost_preset=sentiment_catboost_preset,
        random_seed=random_seed,
        catboost_verbose=catboost_verbose,
    )

    relevance_probs = relevance_model.predict_proba(threshold_features)[:, 1]
    relevance_preds = (relevance_probs >= relevance_threshold).astype(int)
    negative_calibration = {}
    sentiment_thresholds = {}
    if sentiment_val_mentions:
        sentiment_val_probabilities = sentiment_model.predict_proba(val_sentiment_features)
        sentiment_classes = list(sentiment_model.classes_)
        sentiment_thresholds = determine_sentiment_thresholds(sentiment_val_probabilities, sentiment_classes, sentiment_val_labels)
        negative_index = sentiment_classes.index("negative") if "negative" in sentiment_classes else None
        if negative_index is not None:
            negative_labels = np.array([1 if item == "negative" else 0 for item in sentiment_val_labels])
            negative_calibration = compute_binary_calibration(sentiment_val_probabilities[:, negative_index], negative_labels)
    else:
        sentiment_train_probabilities = sentiment_model.predict_proba(train_sentiment_features)
        sentiment_thresholds = determine_sentiment_thresholds(sentiment_train_probabilities, list(sentiment_model.classes_), sentiment_train_labels)
    relevance_calibration = compute_binary_calibration(relevance_probs, threshold_labels)
    metadata = {
        "encoder_name": encoder_name,
        "feature_block": feature_block,
        "relevance_model_family": relevance_model_family,
        "sentiment_model_family": sentiment_model_family,
        "relevance_catboost_preset": relevance_catboost_preset if relevance_model_family == "catboost" else None,
        "sentiment_catboost_preset": sentiment_catboost_preset if sentiment_model_family == "catboost" else None,
        "relevance_threshold": relevance_threshold,
        "relevance_val_pr_auc": float(average_precision_score(threshold_labels, relevance_probs)) if len(set(threshold_labels)) > 1 else 0.0,
        "relevance_val_roc_auc": float(roc_auc_score(threshold_labels, relevance_probs)) if len(set(threshold_labels)) > 1 else 0.0,
        "relevance_val_precision": float(precision_score(threshold_labels, relevance_preds, zero_division=0)),
        "relevance_val_recall": float(recall_score(threshold_labels, relevance_preds, zero_division=0)),
        "relevance_val_recall_at_precision_0_90": float(recall_at_precision(relevance_probs, threshold_labels, min_precision=0.90)),
        "relevance_val_calibration": relevance_calibration,
        "negative_sentiment_val_calibration": negative_calibration,
        "sentiment_thresholds": sentiment_thresholds,
        "tone_training_cleanup": {
            "train": train_sentiment_stats,
            "val": val_sentiment_stats,
            "conflict_groups": len(train_conflicts) + len(val_conflicts),
        },
    }
    return (
        TrainedModels(
            feature_block=feature_block,
            aux_vectorizer=aux_vectorizer,
            relevance_model=relevance_model,
            sentiment_model=sentiment_model,
            metadata=metadata,
        ),
        train_conflicts + val_conflicts,
    )


def _build_training_features(
    mentions: List[CanonicalMention],
    embeddings: np.ndarray,
    *,
    feature_block: str,
    model_family: str,
    aux_vectorizer: Optional[DictVectorizer],
):
    if model_family == "catboost":
        return build_catboost_frame(mentions, embeddings, feature_block=feature_block)
    aux = transform_aux_features(aux_vectorizer, mentions, feature_block=feature_block)
    return combine_features(embeddings, aux), []


def score_mentions(models: TrainedModels, mentions: List[CanonicalMention], embeddings: np.ndarray) -> None:
    if not mentions:
        return
    feature_cache = {}

    def _features_for(family: str):
        if family not in feature_cache:
            feature_cache[family] = models.build_features(mentions, embeddings, family)
        return feature_cache[family]

    relevance_features = _features_for(models.relevance_model.family)
    sentiment_features = _features_for(models.sentiment_model.family)
    relevance_probs = models.relevance_model.predict_proba(relevance_features)[:, 1]
    sentiment_probs = models.sentiment_model.predict_proba(sentiment_features)
    sentiment_classes = list(models.sentiment_model.classes_)
    for index, mention in enumerate(mentions):
        mention.relevance_score = float(relevance_probs[index])
        mention.relevance_label = "relevant" if mention.relevance_score >= float(models.metadata["relevance_threshold"]) else "irrelevant"
        scores = dict(zip(sentiment_classes, sentiment_probs[index]))
        mention.p_negative = float(scores.get("negative", 0.0))
        mention.p_neutral = float(scores.get("neutral", 0.0))
        mention.p_positive = float(scores.get("positive", 0.0))
        mention.sentiment_label, mention.tone_guard_applied, mention.tone_guard_reason = _classify_sentiment(
            models.metadata,
            mention.p_negative,
            mention.p_neutral,
            mention.p_positive,
            mention=mention,
        )


def score_tone_mentions(models: TrainedModels, mentions: List[CanonicalMention], embeddings: np.ndarray) -> None:
    if not mentions:
        return
    sentiment_features = models.build_features(mentions, embeddings, models.sentiment_model.family)
    sentiment_probs = models.sentiment_model.predict_proba(sentiment_features)
    sentiment_classes = list(models.sentiment_model.classes_)
    for index, mention in enumerate(mentions):
        mention.relevance_score = 1.0
        mention.relevance_label = "relevant"
        scores = dict(zip(sentiment_classes, sentiment_probs[index]))
        mention.p_negative = float(scores.get("negative", 0.0))
        mention.p_neutral = float(scores.get("neutral", 0.0))
        mention.p_positive = float(scores.get("positive", 0.0))
        mention.sentiment_label, mention.tone_guard_applied, mention.tone_guard_reason = _classify_sentiment(
            models.metadata,
            mention.p_negative,
            mention.p_neutral,
            mention.p_positive,
            mention=mention,
        )


def compute_relevance_metrics(models: TrainedModels, mentions: List[CanonicalMention], embeddings: np.ndarray) -> Dict[str, float]:
    labeled_mentions = [mention for mention in mentions if mention.weak_relevance_label in {"relevant", "irrelevant"}]
    if not labeled_mentions:
        return {}
    mention_to_index = {mention.mention_id: index for index, mention in enumerate(mentions)}
    indices = [mention_to_index[mention.mention_id] for mention in labeled_mentions]
    features = models.build_features(mentions, embeddings, models.relevance_model.family)
    probabilities = models.relevance_model.predict_proba(_slice_features(features, indices))[:, 1]
    threshold = float(models.metadata["relevance_threshold"])
    y_true = np.array([1 if mention.weak_relevance_label == "relevant" else 0 for mention in labeled_mentions])
    y_pred = (probabilities >= threshold).astype(int)
    metrics = {
        "support": int(len(y_true)),
        "positive_rate": float(np.mean(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probabilities)) if len(set(y_true)) > 1 else 0.0,
        "roc_auc": float(roc_auc_score(y_true, probabilities)) if len(set(y_true)) > 1 else 0.0,
        "recall_at_precision_0_90": float(recall_at_precision(probabilities, y_true, min_precision=0.90)),
    }
    metrics["calibration"] = compute_binary_calibration(probabilities, y_true)
    return metrics


def compute_sentiment_metrics(models: TrainedModels, mentions: List[CanonicalMention], embeddings: np.ndarray) -> Dict[str, float]:
    labeled_mentions = [
        mention
        for mention in mentions
        if mention.weak_sentiment_label in {"negative", "neutral", "positive"}
        and mention.weak_relevance_label == "relevant"
    ]
    if not labeled_mentions:
        return {}
    mention_to_index = {mention.mention_id: index for index, mention in enumerate(mentions)}
    indices = [mention_to_index[mention.mention_id] for mention in labeled_mentions]
    features = models.build_features(mentions, embeddings, models.sentiment_model.family)
    probabilities = models.sentiment_model.predict_proba(_slice_features(features, indices))
    classes = list(models.sentiment_model.classes_)
    y_true = np.array([mention.weak_sentiment_label for mention in labeled_mentions])
    y_pred = []
    adverse_mask = []
    for mention, row in zip(labeled_mentions, probabilities):
        scores = dict(zip(classes, row))
        label, _, _ = _classify_sentiment(
            models.metadata,
            float(scores.get("negative", 0.0)),
            float(scores.get("neutral", 0.0)),
            float(scores.get("positive", 0.0)),
            mention=mention,
        )
        y_pred.append(label)
        adverse_mask.append(bool(mention.adverse_categories))
    y_pred = np.array(y_pred)
    metrics = {
        "support": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "negative_precision": float(precision_score(y_true, y_pred, labels=["negative"], average="macro", zero_division=0)),
        "negative_recall": float(recall_score(y_true, y_pred, labels=["negative"], average="macro", zero_division=0)),
        "negative_f1": float(f1_score(y_true, y_pred, labels=["negative"], average="macro", zero_division=0)),
    }
    class_balance = {label: int(np.sum(y_true == label)) for label in ("negative", "neutral", "positive")}
    metrics["class_balance"] = class_balance
    negative_index = classes.index("negative") if "negative" in classes else None
    if negative_index is not None:
        negative_true = np.array([1 if value == "negative" else 0 for value in y_true])
        metrics["negative_calibration"] = compute_binary_calibration(probabilities[:, negative_index], negative_true)
    adverse_mask_array = np.array(adverse_mask, dtype=bool)
    if np.any(adverse_mask_array):
        adverse_true = y_true[adverse_mask_array]
        adverse_pred = y_pred[adverse_mask_array]
        metrics["adverse_slice"] = {
            "support": int(np.sum(adverse_mask_array)),
            "positive_leakage_rate": float(np.mean(adverse_pred == "positive")),
            "negative_precision": float(precision_score(adverse_true, adverse_pred, labels=["negative"], average="macro", zero_division=0)),
            "negative_recall": float(recall_score(adverse_true, adverse_pred, labels=["negative"], average="macro", zero_division=0)),
            "negative_f1": float(f1_score(adverse_true, adverse_pred, labels=["negative"], average="macro", zero_division=0)),
        }
    return metrics


def _slice_features(features, indices: List[int]):
    if isinstance(features, CatBoostFeatures):
        return CatBoostFeatures(
            rows=[features.rows[index] for index in indices],
            feature_names=features.feature_names,
            cat_feature_names=features.cat_feature_names,
        )
    if hasattr(features, "iloc"):
        return features.iloc[indices]
    return features[indices]
