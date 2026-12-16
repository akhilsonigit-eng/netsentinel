
import json
from pathlib import Path

from backend.ingestion.unsw_loader import load_unsw_dataset

# Load the official UNSW-NB15 test dataset
_, test_df = load_unsw_dataset()

# Select the same first test record used in your prediction smoke test
raw_test_data = test_df.drop(
    columns=["id", "label", "attack_cat"]
)

sample_record = raw_test_data.iloc[0].to_dict()

# Create API request payload
payload = {
    "model_type": "all_features",
    "threshold": 0.35,
    "features": sample_record
}

# Save JSON
output_path = (
    Path(__file__).resolve().parents[2]
    / "artifacts"
    / "netsentinel_api_test.json"
)

output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(payload, file, indent=4, default=str)

print("API test JSON created successfully!")
print(f"File location: {output_path}")
print(f"Number of features: {len(sample_record)}")
print(f"Threshold: {payload['threshold']}")
