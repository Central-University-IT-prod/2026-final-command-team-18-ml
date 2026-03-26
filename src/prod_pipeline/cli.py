from __future__ import annotations

import argparse
import json

from .constants import DEFAULT_EMBED_BATCH_SIZE, DEFAULT_PROGRESS_CHUNK_SIZE
from .online import describe_artifact_bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PROD ML service utilities")
    subparsers = parser.add_subparsers(dest="command", required=True)

    artifacts_info = subparsers.add_parser("artifacts-info", help="Inspect an external artifact bundle")
    artifacts_info.add_argument("--artifacts-dir", required=True, help="Directory containing models.joblib and training_manifest.json")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--input", required=True, help="Path to raw Excel file or prepared dataset")
    common.add_argument("--brand-config", required=True, help="Path to brand_config JSON")
    common.add_argument(
        "--encoder-backend",
        default="sentence-transformer",
        choices=["sentence-transformer", "hash"],
        help="Embedding backend",
    )
    common.add_argument(
        "--encoder-model",
        default="intfloat/multilingual-e5-large-instruct",
        help="SentenceTransformer model name",
    )
    common.add_argument("--max-rows", type=int, default=None, help="Optional row cap for smoke runs")
    common.add_argument("--train-end", default=None, help="Override train split end date (YYYY-MM-DD)")
    common.add_argument("--val-end", default=None, help="Override validation split end date (YYYY-MM-DD)")
    common.add_argument("--test-end", default=None, help="Override test split end date (YYYY-MM-DD)")
    common.add_argument("--embed-batch-size", type=int, default=DEFAULT_EMBED_BATCH_SIZE, help="Embedding batch size")
    common.add_argument(
        "--progress-chunk-size",
        type=int,
        default=DEFAULT_PROGRESS_CHUNK_SIZE,
        help="Number of rows between progress updates during embedding",
    )

    prepare_parser = subparsers.add_parser("prepare-dataset", parents=[common], help="Convert raw Excel into a prepared parquet dataset")
    prepare_parser.add_argument("--output-dir", required=True, help="Directory for prepared dataset files")
    prepare_parser.add_argument("--include-jsonl", action="store_true", help="Also write prepared JSONL alongside parquet")

    train_parser = subparsers.add_parser("train", parents=[common], help="Train reproducible offline models")
    train_parser.add_argument("--artifacts-dir", required=True, help="Directory for saved models")
    train_parser.add_argument("--canonical-output", default=None, help="Optional JSONL path for canonical mentions")
    train_parser.add_argument("--feature-block", default="E+A+B", choices=["E", "E+A", "E+A+B"])
    train_parser.add_argument("--relevance-model-family", default="logistic", choices=["logistic", "catboost"])
    train_parser.add_argument("--sentiment-model-family", default="catboost", choices=["logistic", "catboost"])
    train_parser.add_argument("--relevance-catboost-preset", default="medium", choices=["small", "medium", "regularized"])
    train_parser.add_argument("--sentiment-catboost-preset", default="medium", choices=["small", "medium", "regularized"])

    evaluate_parser = subparsers.add_parser("evaluate", parents=[common], help="Evaluate a trained bundle on the held-out split")
    evaluate_parser.add_argument("--artifacts-dir", required=True, help="Directory with saved models")
    evaluate_parser.add_argument("--output", required=True, help="Path to metrics JSON")

    audit_parser = subparsers.add_parser("audit", parents=[common], help="Produce dataset audit and split diagnostics")
    audit_parser.add_argument("--output", required=True, help="Path to audit JSON")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "artifacts-info":
        print(json.dumps(describe_artifact_bundle(args.artifacts_dir), ensure_ascii=False, indent=2, sort_keys=True))
        return
    from .audit import build_audit_report
    from .config import BrandConfig
    from .dataset import load_mentions_input, prepare_dataset
    from .embeddings import build_embedder
    from .evaluate import evaluate_pipeline
    from .splits import TEST_END, TRAIN_END, VAL_END, parse_boundary
    from .training import train_pipeline

    config = BrandConfig.load(args.brand_config)
    embedder = build_embedder(args.encoder_backend, args.encoder_model)
    train_end = parse_boundary(args.train_end, TRAIN_END)
    val_end = parse_boundary(args.val_end, VAL_END)
    test_end = parse_boundary(args.test_end, TEST_END)
    if args.command == "prepare-dataset":
        payload = prepare_dataset(
            input_path=args.input,
            brand_config=config,
            output_dir=args.output_dir,
            max_rows=args.max_rows,
            include_jsonl=args.include_jsonl,
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return
    if args.command == "train":
        payload = train_pipeline(
            input_path=args.input,
            brand_config=config,
            artifacts_dir=args.artifacts_dir,
            embedder=embedder,
            max_rows=args.max_rows,
            train_end=train_end,
            val_end=val_end,
            test_end=test_end,
            feature_block=args.feature_block,
            relevance_model_family=args.relevance_model_family,
            sentiment_model_family=args.sentiment_model_family,
            relevance_catboost_preset=args.relevance_catboost_preset,
            sentiment_catboost_preset=args.sentiment_catboost_preset,
            embed_batch_size=args.embed_batch_size,
            progress_chunk_size=args.progress_chunk_size,
            canonical_output=args.canonical_output,
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return
    if args.command == "evaluate":
        payload = evaluate_pipeline(
            input_path=args.input,
            brand_config=config,
            artifacts_dir=args.artifacts_dir,
            output_path=args.output,
            embedder=embedder,
            max_rows=args.max_rows,
            train_end=train_end,
            val_end=val_end,
            test_end=test_end,
            embed_batch_size=args.embed_batch_size,
            progress_chunk_size=args.progress_chunk_size,
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return
    if args.command == "audit":
        loaded = load_mentions_input(args.input, config, max_rows=args.max_rows)
        report = build_audit_report(
            loaded.mentions,
            stats=loaded.stats,
            train_end=train_end,
            val_end=val_end,
            test_end=test_end,
        )
        from .io import write_json

        write_json(args.output, report)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
