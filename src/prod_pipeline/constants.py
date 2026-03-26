from __future__ import annotations

from datetime import datetime


ONLINE_SERVICE_SCHEMA_VERSION = "backend-event-inference-v1"
PREPARED_DATASET_SCHEMA_VERSION = "prepared-dataset-v2"
PRODUCTION_ENCODER_BACKEND = "sentence-transformer"
EVENT_ENCODER_BACKEND = PRODUCTION_ENCODER_BACKEND
EVENT_ENCODER_MODEL = "intfloat/multilingual-e5-large-instruct"

DEFAULT_RANDOM_SEED = 42
DEFAULT_EMBED_BATCH_SIZE = 128
DEFAULT_PROGRESS_CHUNK_SIZE = 512

TRAIN_END = datetime(2026, 2, 20, 23, 59, 59)
VAL_END = datetime(2026, 2, 25, 23, 59, 59)
TEST_END = datetime(2026, 3, 4, 23, 59, 59)
