# deadwoodai/utils/progress.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Optional

import time


class _DummyProgress:
    """Fallback if 'rich' isn't installed. Minimal % display, no fancy bars."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._start = time.time()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def track(self, iterable: Iterable[Any], total: Optional[int] = None, description: str = "") -> Iterator[Any]:
        if not self.enabled:
            yield from iterable
            return

        if total is None:
            try:
                total = len(iterable)  # type: ignore[arg-type]
            except Exception:
                total = None

        last = time.time()
        count = 0
        for item in iterable:
            yield item
            count += 1
            now = time.time()
            if now - last >= 0.5:
                if total:
                    pct = 100.0 * count / total
                    elapsed = now - self._start
                    rate = count / elapsed if elapsed > 0 else 0.0
                    eta = (total - count) / rate if rate > 0 else float("nan")
                    print(f"[{description}] {count}/{total} ({pct:5.1f}%)  ETA ~ {eta:0.1f}s", end="\r")
                else:
                    print(f"[{description}] {count}", end="\r")
                last = now
        print()

    def advance(self, *_args, **_kwargs):
        return

    def add_task(self, *_args, **_kwargs):
        return 0

    def update(self, *_args, **_kwargs):
        return


@dataclass
class ProgressManager:
    """
    A tiny wrapper around rich.progress.Progress providing:
      - track(iterable, total, description): yields items with bar + % + ETA
    """

    enabled: bool = True
    transient: bool = False

    def __post_init__(self) -> None:
        self._rich = None
        self._progress = None

        if not self.enabled:
            self._progress = _DummyProgress(enabled=False)
            return

        try:
            from rich.progress import (
                Progress,
                SpinnerColumn,
                BarColumn,
                TextColumn,
                TimeElapsedColumn,
                TimeRemainingColumn,
                MofNCompleteColumn,
            )
            self._rich = True
            self._progress = Progress(
                SpinnerColumn(),
                TextColumn("[bold]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TextColumn("[cyan]{task.percentage:>5.1f}%"),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                transient=self.transient,
            )
        except Exception:
            self._progress = _DummyProgress(enabled=True)

    def __enter__(self):
        if hasattr(self._progress, "__enter__"):
            return self._progress.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        if hasattr(self._progress, "__exit__"):
            return self._progress.__exit__(exc_type, exc, tb)
        return False

    def track(self, iterable: Iterable[Any], total: Optional[int] = None, description: str = "") -> Iterator[Any]:
        if hasattr(self._progress, "track"):
            return self._progress.track(iterable, total=total, description=description)  # type: ignore[return-value]
        # fallback (shouldn't happen)
        return iter(iterable)