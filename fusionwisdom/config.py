"""Application settings and paths."""

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / 'assets'
MAX_IMAGE_BYTES = 10 * 1024 * 1024
CORS_ORIGINS = [origin.strip() for origin in os.getenv(
    'CORS_ORIGINS', 'http://localhost:5173,http://127.0.0.1:5173'
).split(',') if origin.strip()]
MAX_JACCARD_DISTANCE = float(os.getenv('MAX_JACCARD_DISTANCE', '0.75'))

if not 0 <= MAX_JACCARD_DISTANCE < 1:
    raise ValueError('MAX_JACCARD_DISTANCE must be between 0 and 1 (exclusive)')
