
import pandas as pd


def validate_dataset(df: pd.DataFrame, dataset_name: str):
    print(f"\n{'=' * 45}")
    print(f"VALIDATION: {dataset_name}")
    print(f"{'=' * 45}")

    # 1. Dataset dimensions
    print("\nDataset shape:", df.shape)

    # 2. Missing values
    print("\nMissing values:", df.isnull().sum().sum())

    # 3. Duplicate records
    print("Duplicate records:", df.duplicated().sum())

    # 4. Data types
    print("\nData types:")
    print(df.dtypes.value_counts())

    # 5. Target distribution
    if "label" in df.columns:
        print("\nTarget distribution:")
        print(df["label"].value_counts())

    # 6. Attack categories
    if "attack_cat" in df.columns:
        print("\nAttack categories:")
        print(df["attack_cat"].value_counts(dropna=False))


if __name__ == "__main__":
    from backend.ingestion.unsw_loader import load_unsw_dataset

    train_df, test_df = load_unsw_dataset()

    validate_dataset(train_df, "Training Dataset")
    validate_dataset(test_df, "Testing Dataset")
