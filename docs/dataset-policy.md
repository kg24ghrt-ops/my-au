# Dataset policy — PocketMind M1

## Provenance & licensing

- Every corpus must document its source and license.
- No silent website scraping or large dataset downloads.
- Local UTF-8 text files supported.
- English (Latin script) public-domain or properly licensed text only.

## Dataset pipeline (implemented)

The `src/dataset/` module provides:

- **UTF-8 validation**: strict UTF-8 checking; invalid records detected and counted
- **Unicode normalization**: optional NFC normalization
- **Deduplication**: exact duplicate removal
- **Length filtering**: configurable min/max document length
- **Deterministic train/val split**: seeded RNG shuffle, no leakage
- **Language detection**: heuristic based on Unicode script ranges (Latin script => "en"; English-only model)
- **Sequence construction**: fixed-length next-token blocks from token IDs
- **Statistics**: document counts, byte/char counts, duplicates removed, invalid records

## Processing guarantees

- No automatic downloads
- No invented training examples
- Deterministic loading (seeded shuffle)
- Train/validation separation before any shuffle
- Chunked processing to avoid unnecessary RAM usage
- Small storage footprint

## Status

Dataset pipeline is implemented but no real-data training has been run.
Synthetic data is used strictly for unit tests.
