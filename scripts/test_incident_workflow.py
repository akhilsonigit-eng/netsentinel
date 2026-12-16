
import requests
import pandas as pd
import json
from pathlib import Path

BASE_URL = "http://127.0.0.1:8000"
PREDICT_URL = f"{BASE_URL}/api/v1/predict"
INCIDENT_URL = f"{BASE_URL}/api/v1/incidents/"

DATASET_PATH = Path(
    "data/raw/UNSW-NB15/UNSW_NB15_testing-set.csv"
)

# 1. Load dataset
df = pd.read_csv(DATASET_PATH)

# 2. Select 10 normal and 10 attack records
normal_records = df[df["label"] == 0].sample(
    n=10, random_state=42
)

attack_records = df[df["label"] == 1].sample(
    n=10, random_state=42
)

test_records = pd.concat([
    normal_records,
    attack_records
])

# 3. Get existing incidents before testing
response = requests.get(INCIDENT_URL, timeout=30)
response.raise_for_status()

old_incidents = response.json()
old_ids = {
    incident["incident_id"]
    for incident in old_incidents
}

print("Existing incidents:", len(old_incidents))
print("\nStarting 20 prediction tests...\n")

results = []

# 4. Send records to prediction API
for index, row in test_records.iterrows():

    actual_label = int(row["label"])

    features = row.drop(
        labels=["id", "label", "attack_cat"]
    )

    features = json.loads(features.to_json())

    payload = {
        "features": features,
        "model_type": "all_features"
    }

    try:
        response = requests.post(
            PREDICT_URL,
            json=payload,
            timeout=60
        )
        response.raise_for_status()

        result = response.json()

        predicted_label = result["prediction_label"]

        results.append({
            "dataset_index": index,
            "actual": "Attack" if actual_label == 1 else "Normal",
            "predicted": predicted_label,
            "confidence": (
                result["attack_probability"]
                if predicted_label == "Attack"
                else result["normal_probability"]
            )
        })

        print(
            f"Index: {index} | "
            f"Actual: {'Attack' if actual_label else 'Normal'} | "
            f"Predicted: {predicted_label}"
        )

    except requests.RequestException as error:
        print(f"API error for index {index}: {error}")

# 5. Get incidents after testing
response = requests.get(INCIDENT_URL, timeout=30)
response.raise_for_status()

new_incidents = response.json()

new_ids = {
    incident["incident_id"]
    for incident in new_incidents
}

created_ids = new_ids - old_ids

# 6. Display results
results_df = pd.DataFrame(results)

print("\n========== TEST SUMMARY ==========")
print("Records tested:", len(results_df))

if not results_df.empty:
    print("\nActual vs Predicted:")
    print(
        pd.crosstab(
            results_df["actual"],
            results_df["predicted"]
        )
    )

    predicted_attacks = (
        results_df["predicted"] == "Attack"
    ).sum()

    print("\nPredicted attacks:", predicted_attacks)
    print("New incidents created:", len(created_ids))

    print("\nNew incident IDs:")
    for incident_id in sorted(created_ids):
        print(incident_id)

    if len(created_ids) == predicted_attacks:
        print("\nPASS: Every predicted attack created one incident.")
    else:
        print("\nCHECK: Incident count does not match attack predictions.")

results_df.to_csv(
    "artifacts/incident_workflow_test_results.csv",
    index=False
)

print("\nResults saved to:")
print("artifacts/incident_workflow_test_results.csv")
