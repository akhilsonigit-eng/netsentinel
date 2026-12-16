
import matplotlib.pyplot as plt
import seaborn as sns

from backend.ingestion.unsw_loader import load_unsw_dataset


def perform_eda(df, dataset_name):

    print(f"\nEDA Report: {dataset_name}")

    # 1. Dataset information
    print("\nDataset shape:", df.shape)
    print("\nDataset information:")
    df.info()

    # 2. Target distribution
    print("\nNormal vs Attack:")
    print(df["label"].value_counts())

    # 3. Attack category distribution
    print("\nAttack categories:")
    print(df["attack_cat"].value_counts())

    # 4. Target distribution chart
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="label")
    plt.title(f"Normal vs Attack - {dataset_name}")
    plt.xlabel("Label (0 = Normal, 1 = Attack)")
    plt.ylabel("Number of Records")
    plt.tight_layout()
    plt.show()

    # 5. Attack category chart
    plt.figure(figsize=(10, 6))
    sns.countplot(
        data=df,
        y="attack_cat",
        order=df["attack_cat"].value_counts().index
    )
    plt.title(f"Attack Category Distribution - {dataset_name}")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    train_df, test_df = load_unsw_dataset()

    perform_eda(train_df, "Training Dataset")
    perform_eda(test_df, "Testing Dataset")
