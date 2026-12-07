from pathlib import Path

import numpy as np
import pandas as pd

from api_client import fetch_schema

OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "sample_data"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

schema = fetch_schema()

dates = schema["required_dates"]

rng = np.random.default_rng(42)

readings = rng.uniform(
    5,
    25,
    size=len(dates)
).round(2)

# ----------------------------------------
# Sample 1: Complete readings
# ----------------------------------------

complete = pd.DataFrame({
    "date": dates,
    "consumption": readings
})

complete.to_csv(
    OUTPUT_DIR / "complete_consumer.csv",
    index=False
)

# ----------------------------------------
# Sample 2: Missing readings
# ----------------------------------------

missing = complete.copy()

missing_indices = rng.choice(
    len(dates),
    size=100,
    replace=False
)

missing.loc[
    missing_indices,
    "consumption"
] = np.nan

missing.to_csv(
    OUTPUT_DIR / "missing_readings_consumer.csv",
    index=False
)

# ----------------------------------------
# Sample 3: Insufficient data
# ----------------------------------------

insufficient = complete.copy()

insufficient.loc[
    10:,
    "consumption"
] = np.nan

insufficient.to_csv(
    OUTPUT_DIR / "insufficient_data_consumer.csv",
    index=False
)

print("Demo CSV files generated successfully!")

for path in OUTPUT_DIR.glob("*.csv"):

    print(path.name)