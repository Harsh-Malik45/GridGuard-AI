from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "frontend" / "sample_data"

PREDICTIONS_PATH = (
    ROOT / "reports" / "phase7" / "predictions"
    / "held_out_test_predictions.csv"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load saved evaluation results
predictions = pd.read_csv(PREDICTIONS_PATH)

# Load consumption data and missing mask
X_test = pd.read_pickle(DATA_DIR / "X_test.pkl.gz")

missing_mask = pd.read_pickle(
    DATA_DIR / "test_missing_mask.pkl.gz"
)

# Verify alignment
assert X_test.index.is_unique
assert predictions["row_index"].is_unique
assert X_test.index.equals(missing_mask.index)
assert X_test.columns.equals(missing_mask.columns)

assert set(predictions["row_index"]) == set(X_test.index)

# Restore original missing readings
X_raw = X_test.mask(missing_mask)

X_raw.columns = pd.to_datetime(
    X_raw.columns
).strftime("%Y-%m-%d")

# Calculate available readings
available = X_raw.notna().sum(axis=1)

predictions["available_readings"] = (
    predictions["row_index"].map(available)
)

# Select eligible flagged consumers
flagged = predictions[
    (predictions["prediction"] == 1)
    & (predictions["available_readings"] >= 30)
].sort_values(
    "calibrated_probability",
    ascending=False
)

# Select eligible non-flagged consumers
not_flagged = predictions[
    (predictions["prediction"] == 0)
    & (predictions["available_readings"] >= 30)
].sort_values(
    "calibrated_probability",
    ascending=True
)

assert len(flagged) >= 5
assert len(not_flagged) >= 4

# =====================================
# SINGLE FLAGGED CONSUMER
# =====================================

selected = flagged.iloc[0]

row_index = selected["row_index"]

readings = X_raw.loc[row_index]

single_data = pd.DataFrame({
    "date": X_raw.columns,
    "consumption": readings.to_numpy()
})

single_path = OUTPUT_DIR / "flagged_consumer.csv"

single_data.to_csv(
    single_path,
    index=False
)

print("\nSingle flagged consumer generated")
print("Expected risk:",
      f"{selected['calibrated_probability']:.2%}")

print("Available readings:",
      int(selected["available_readings"]))

print("Expected status: Flagged for Inspection")

# =====================================
# MIXED BULK DATASET
# =====================================

selected_records = pd.concat([
    flagged.head(5),
    not_flagged.head(4)
])

bulk_data = X_raw.loc[
    selected_records["row_index"].tolist()
].copy()

bulk_data.index = [
    f"TEST_{i:03d}"
    for i in range(1, 10)
]

# Add synthetic insufficient-data consumer
insufficient = pd.Series(
    float("nan"),
    index=X_raw.columns
)

insufficient.iloc[:10] = 15.0

bulk_data.loc["TEST_010"] = insufficient

bulk_data.index.name = "consumer_id"

bulk_path = OUTPUT_DIR / "bulk_flagged_demo.csv"

bulk_data.reset_index().to_csv(
    bulk_path,
    index=False
)

print("\nBulk flagged dataset generated")

print("Total consumers:", len(bulk_data))
print("Expected flagged: 5")
print("Expected not flagged: 4")
print("Expected insufficient data: 1")

print("\nGenerated files:")
print(single_path)
print(bulk_path)

print("\nData preparation completed successfully!")