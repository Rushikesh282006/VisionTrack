"""
VisionTrack - Dataset Partitioning Engine
=========================================
Leak-free, deterministic dataset splitting developed during Day 2.
"""

import random
from collections import defaultdict
from typing import Callable, Optional


def split_dataset(
    sample_ids: list[str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    group_key: Optional[Callable[[str], str]] = None,
) -> dict[str, list[str]]:
    """
    Splits sample IDs into train, val, and test sets reproducibly.

    Uses a local `random.Random(seed)` instance so global RNG state is never mutated.
    When `group_key` is provided (e.g. a driving-sequence extractor), all frames
    sharing the same group key are kept inside the same split to prevent temporal leakage.

    Args:
        sample_ids: List of file stem identifiers.
        train_ratio: Fraction for training set.
        val_ratio: Fraction for validation set.
        test_ratio: Fraction for test set.
        seed: Random seed for deterministic reproducibility.
        group_key: Optional function mapping each sample ID to its sequence/group ID.

    Returns:
        {"train": [...], "val": [...], "test": [...]}
    """
    total_ratio = train_ratio + test_ratio + val_ratio
    if not abs(total_ratio - 1.0) < 1e-4:
        raise ValueError(f"Sum of split ratios must be 1.0, got: {total_ratio}")

    rng = random.Random(seed)

    if group_key is not None:
        grouped: dict[str, list[str]] = defaultdict(list)
        for sample_id in sample_ids:
            grouped[group_key(sample_id)].append(sample_id)

        group_ids = list(grouped.keys())
        rng.shuffle(group_ids)
        n_groups = len(group_ids)
        n_train = int(n_groups * train_ratio)
        n_val = int(n_groups * val_ratio)

        train_data = sorted(s for g in group_ids[:n_train] for s in grouped[g])
        val_data = sorted(s for g in group_ids[n_train : n_train + n_val] for s in grouped[g])
        test_data = sorted(s for g in group_ids[n_train + n_val :] for s in grouped[g])
        return {"train": train_data, "val": val_data, "test": test_data}

    shuffled_data = sample_ids.copy()
    rng.shuffle(shuffled_data)
    n = len(shuffled_data)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_data = sorted(shuffled_data[:n_train])
    val_data = sorted(shuffled_data[n_train : n_train + n_val])
    test_data = sorted(shuffled_data[n_train + n_val :])

    return {
        "train": train_data,
        "val": val_data,
        "test": test_data,
    }
