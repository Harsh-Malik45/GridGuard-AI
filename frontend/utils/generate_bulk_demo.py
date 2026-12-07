from pathlib import Path

import numpy as np
import pandas as pd

from api_client import fetch_schema

# ----------------------------------------
# Output directory
# ----------------------------------------

OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "sample_data"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ----------------------------------------
# Fetch required dates
# ----------------------------------------

schema = fetch_schema()

dates = schema["required_dates"]

rng = np.random.default_rng(42)

# ----------------------------------------
# Generate synthetic consumers
# ----------------------------------------

def generate_dataset(n_consumers):

    values = rng.uniform(
        5,
        25,
        size=(n_consumers, len(dates))
    ).round(2)

    # Introduce varied consumption patterns
    for i in range(n_consumers):

        if i % 4 == 0:

            values[i] *= 0.6

        elif i % 4 == 1:

            values[i] *= 1.5

        elif i % 4 == 2:

            values[i, 300:600] *= 0.5

        # Introduce missing readings
        if i % 3 == 0:

            indices = rng.choice(
                len(dates),
                size=100,
                replace=False
            )

            values[i, indices] = np.nan

    # Introduce insufficient-data consumers
    insufficient_count = max(
        1,
        int(n_consumers * 0.03)
    )

    for i in range(
        n_consumers - insufficient_count,
        n_consumers
    ):

        values[i, 10:] = np.nan

    data = pd.DataFrame(
        values,
        columns=dates
    )

    data.insert(
        0,
        "consumer_id",
        [
            f"DEMO_{i:04d}"
            for i in range(
                1,
                n_consumers + 1
            )
        ]
    )

    return data

# ----------------------------------------
# Save demo datasets
# ----------------------------------------

for size in [10, 100, 500, 1000]:

    data = generate_dataset(size)

    path = (
        OUTPUT_DIR
        / f"bulk_demo_{size}.csv"
    )

    data.to_csv(
        path,
        index=False
    )

    print(
        f"{path.name} | "
        f"Consumers: {size} | "
        f"Size: {path.stat().st_size / 1024:.2f} KB"
    )

print("\nBulk demo datasets generated successfully!")