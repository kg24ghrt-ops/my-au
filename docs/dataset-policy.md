# Dataset policy — PocketMind M1

## Provenance & licensing

- Every corpus must document its source and license.
- No silent website scraping or large dataset downloads.
- Local UTF-8 text files and user-supplied corpora supported.
- English public-domain text and properly licensed Burmese text only.

## Processing

- Remove exact duplicates.
- Consistent Unicode normalization.
- Detect malformed input (invalid UTF-8 rejected).
- Prevent validation leakage (train/val split before any shuffle).
- Chunked processing to avoid unnecessary RAM usage.
- Small storage footprint.

## Status

The dataset pipeline (`src/dataset/`) is a stub in M1. Real bilingual corpora
must be supplied by the user and their provenance recorded before training.
