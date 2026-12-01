"""Chronological train/development/validation/test splitting (no random shuffling)."""

from __future__ import annotations

from dataclasses import dataclass

from trader_replication.config.settings import SplitConfig
from trader_replication.schemas.strategy import MarketCandle


@dataclass(frozen=True)
class ChronologicalSplit:
    """Index bounds [start, end) for one chronological dataset split."""

    name: str
    start_idx: int
    end_idx: int

    @property
    def count(self) -> int:
        return max(0, self.end_idx - self.start_idx)


def compute_chronological_splits(
    candles: list[MarketCandle],
    split_config: SplitConfig,
) -> list[ChronologicalSplit]:
    """Partition candles chronologically into development, validation, and test slices."""
    n = len(candles)
    if n < 3:
        return [
            ChronologicalSplit(name="development", start_idx=0, end_idx=n),
            ChronologicalSplit(name="validation", start_idx=n, end_idx=n),
            ChronologicalSplit(name="test", start_idx=n, end_idx=n),
        ]

    dev_end = max(1, int(round(n * split_config.development_ratio)))
    val_ratio = split_config.development_ratio + split_config.validation_ratio
    val_end = max(dev_end + 1, int(round(n * val_ratio)))
    if val_end >= n:
        val_end = max(dev_end, n - 1)

    return [
        ChronologicalSplit(name="development", start_idx=0, end_idx=dev_end),
        ChronologicalSplit(name="validation", start_idx=dev_end, end_idx=val_end),
        ChronologicalSplit(name="test", start_idx=val_end, end_idx=n),
    ]
