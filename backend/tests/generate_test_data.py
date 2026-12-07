import json

from pathlib import Path

import numpy as np
import pandas as pd

from src.inference.validation import (
    get_expected_dates
)

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "sample_data"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

rng = np.random.default_rng(42)

dates = get_expected_dates().strftime(
    "%Y-%m-%d"
).tolist()

# ----------------------------------------
# Single consumer sample
# ----------------------------------------

readings = rng.uniform(
    5,
    25,
    size=len(dates)
).round(2)

single_request = {
    "consumer_id": "TEST_001",
    "readings": {
        date: float(value)
        for date, value in zip(
            dates,
            readings
        )
    }
}

with open(
    OUTPUT_DIR / "single_prediction.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        single_request,
        file,
        indent=4
    )

# ----------------------------------------
# SHAP explanation sample
# ----------------------------------------

explanation_request = {
    **single_request,
    "top_n": 10
}

with open(
    OUTPUT_DIR / "explanation_request.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        explanation_request,
        file,
        indent=4
    )

# ----------------------------------------
# Bulk prediction sample
# ----------------------------------------

bulk_data = rng.uniform(
    5,
    25,
    size=(10, len(dates))
).round(2)

# Simulate missing readings
bulk_data[1, :100] = np.nan

# Simulate insufficient data
bulk_data[9, 10:] = np.nan

bulk_df = pd.DataFrame(
    bulk_data,
    columns=dates
)

bulk_df.insert(
    0,
    "consumer_id",
    [
        f"TEST_{i:03d}"
        for i in range(1, 11)
    ]
)

bulk_df.to_csv(
    OUTPUT_DIR / "bulk_prediction.csv",
    index=False
)

print("API testing files generated successfully!")

for path in OUTPUT_DIR.iterdir():

    print(
        f"{path.name}: "
        f"{path.stat().st_size / 1024:.2f} KB"
    )