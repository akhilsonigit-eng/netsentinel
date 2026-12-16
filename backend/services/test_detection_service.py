
from backend.ingestion.unsw_loader import load_unsw_dataset
from backend.services.detection_service import DetectionService


def main():

    # Load official test dataset
    _, test_df = load_unsw_dataset()

    # Initialize detection service
    service = DetectionService()

    # Select one normal and one attack record
    normal_record = test_df[
        test_df["label"] == 0
    ].iloc[[0]]

    attack_record = test_df[
        test_df["label"] == 1
    ].iloc[[0]]

    samples = [
        ("Normal", normal_record),
        ("Attack", attack_record)
    ]

    for actual_label, record in samples:

        features = record.drop(
            columns=["id", "label", "attack_cat"],
            errors="ignore"
        ).iloc[0].to_dict()

        result = service.detect(features)

        print("\n" + "=" * 50)
        print(f"Actual Label: {actual_label}")
        print("=" * 50)

        for key, value in result.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
