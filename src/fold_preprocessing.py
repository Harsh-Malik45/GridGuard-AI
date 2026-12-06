
import numpy as np
import pandas as pd


class HybridConsumptionImputer:

    def __init__(
        self,
        max_gap=7,
        minimum_observed=30,
        batch_size=1000
    ):

        self.max_gap = max_gap

        self.minimum_observed = minimum_observed

        self.batch_size = batch_size


    def fit(self, X):

        self.columns_ = X.columns.copy()

        self.daily_medians_ = X.median(axis=0)

        self.global_median_ = float(
            self.daily_medians_.median()
        )

        if not np.isfinite(self.global_median_):

            raise ValueError(
                "No usable training observations."
            )

        self.daily_medians_ = (
            self.daily_medians_.fillna(
                self.global_median_
            )
        )

        return self


    def _short_gap_interpolation(self, row):

        values = row.to_numpy(
            dtype=np.float64,
            copy=True
        )

        missing = np.isnan(values)

        if not missing.any():
            return values

        positions = np.flatnonzero(missing)

        groups = np.split(
            positions,
            np.where(np.diff(positions) != 1)[0] + 1
        )

        for group in groups:

            start = group[0]

            end = group[-1]

            if (
                len(group) <= self.max_gap
                and start > 0
                and end < len(values) - 1
                and np.isfinite(values[start - 1])
                and np.isfinite(values[end + 1])
            ):

                values[start:end + 1] = np.linspace(

                    values[start - 1],

                    values[end + 1],

                    len(group) + 2

                )[1:-1]

        return values


    def transform(self, X):

        if not X.columns.equals(self.columns_):

            raise ValueError(
                "Consumption date schema mismatch."
            )

        output_batches = []

        for start in range(
            0,
            len(X),
            self.batch_size
        ):

            batch = X.iloc[
                start:start + self.batch_size
            ]

            observed_counts = batch.notna().sum(axis=1)

            consumer_medians = batch.median(axis=1)

            interpolated = np.vstack([

                self._short_gap_interpolation(row)

                for _, row in batch.iterrows()

            ])

            filled = pd.DataFrame(

                interpolated,

                index=batch.index,

                columns=batch.columns

            )

            eligible_medians = consumer_medians.where(

                observed_counts >= self.minimum_observed

            )

            filled = filled.T.fillna(
                eligible_medians
            ).T

            filled = filled.fillna(
                self.daily_medians_
            )

            filled = filled.fillna(
                self.global_median_
            )

            filled = filled.where(
                batch.isna(),
                batch
            )

            output_batches.append(filled)

        result = pd.concat(output_batches)

        if result.isna().any().any():

            raise ValueError(
                "Missing values remain after imputation."
            )

        return result


    def fit_transform(self, X):

        return self.fit(X).transform(X)
