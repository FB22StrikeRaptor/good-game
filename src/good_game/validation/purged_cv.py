from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PurgedFold:
    fold_id: int
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex
    horizon_days: int
    embargo_days: int


class PurgedEmbargoedKFold:
    """
    Purged & Embargoed K-Fold Cross-Validation on panel dates (López de Prado 2018):
      - Each sample at date index `i` has forward label span `[i, i + horizon_days + 1]`.
      - Purge: delete any training `i` whose span `[i, i + horizon_days + 1]` overlaps
        `[test_start_idx, test_end_idx]` OR extends past the CV boundary `D - 1`.
      - Embargo: delete `embargo_days` trading sessions immediately after `test_end_idx`.
    """

    def __init__(self, n_splits: int = 5, horizon_days: int = 20, embargo_days: int = 5) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = int(n_splits)
        self.horizon_days = int(horizon_days)
        self.embargo_days = int(embargo_days)

    def split_dates(self, dates: pd.DatetimeIndex) -> list[PurgedFold]:
        u_dates = pd.DatetimeIndex(dates).unique().sort_values()
        n_d = len(u_dates)
        fold_bounds = np.array_split(np.arange(n_d), self.n_splits)
        folds: list[PurgedFold] = []

        # Never allow training labels to extend beyond the end of `u_dates` (prevents leaking into Val!)
        max_valid_train_idx = n_d - 1 - (self.horizon_days + 1)

        for k, test_idx_arr in enumerate(fold_bounds):
            t_start = int(test_idx_arr[0])
            t_end = int(test_idx_arr[-1])

            train_indices: list[int] = []
            for i in range(0, max_valid_train_idx + 1):
                span_end = i + self.horizon_days + 1
                # Overlaps test [t_start, t_end] iff i <= t_end and span_end >= t_start
                overlaps_test = (i <= t_end) and (span_end >= t_start)
                in_post_embargo = (t_end < i <= t_end + self.embargo_days)
                if not overlaps_test and not in_post_embargo:
                    train_indices.append(i)

            folds.append(
                PurgedFold(
                    fold_id=k,
                    train_dates=u_dates[np.array(train_indices, dtype=np.int64)],
                    test_dates=u_dates[test_idx_arr],
                    horizon_days=self.horizon_days,
                    embargo_days=self.embargo_days,
                )
            )
        return folds


def generate_annual_wfo_splits(
    dates: pd.DatetimeIndex,
    start_oos_year: int = 2008,
    end_oos_year: int = 2021,
    horizon_days: int = 20,
    allow_final_oos: bool = False,
) -> list[PurgedFold]:
    """
    Generate annual expanding walk-forward splits (refitting once every January),
    strictly purging `horizon_days + 1` trading sessions prior to each year's first NYSE day
    so training labels `[t_i, t_i + H + 1]` never touch OOS January opens.
    """
    if not allow_final_oos and end_oos_year >= 2022:
        raise PermissionError(
            f"VAULTED FINAL-OOS VIOLATION: end_oos_year={end_oos_year} >= 2022 while allow_final_oos=False"
        )

    u_dates = pd.DatetimeIndex(dates).unique().sort_values()
    years = u_dates.year
    splits: list[PurgedFold] = []

    for idx_y, yr in enumerate(range(start_oos_year, end_oos_year + 1)):
        test_pos = np.where(years == yr)[0]
        if len(test_pos) == 0:
            continue
        first_test_pos = int(test_pos[0])
        # Training index i satisfies i + horizon_days + 1 < first_test_pos
        last_train_pos = first_test_pos - (horizon_days + 1) - 1
        if last_train_pos < 252:
            raise ValueError(f"Insufficient training history prior to WFO year {yr}")
        train_pos = np.arange(0, last_train_pos + 1, dtype=np.int64)
        splits.append(
            PurgedFold(
                fold_id=idx_y,
                train_dates=u_dates[train_pos],
                test_dates=u_dates[test_pos],
                horizon_days=horizon_days,
                embargo_days=0,
            )
        )
    return splits
