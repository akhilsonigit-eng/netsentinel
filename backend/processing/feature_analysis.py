
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from backend.ingestion.unsw_loader import load_unsw_dataset


FEATURES = [
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate"
]


def compare_distributions(df):
    for feature in FEATURES:

        transformed = np.log1p(df[feature])

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        sns.histplot(
            df[feature],
            bins=50,
            ax=axes[0]
        )
        axes[0].set_title(f"Original: {feature}")

        sns.histplot(
            transformed,
            bins=50,
            ax=axes[1]
        )
        axes[1].set_title(f"Log1p: {feature}")

        plt.tight_layout()
        plt.show()

        print(f"\nFeature: {feature}")
        print("Original skewness:", round(df[feature].skew(), 3))
        print("Transformed skewness:", round(transformed.skew(), 3))


if __name__ == "__main__":
    train_df, test_df = load_unsw_dataset()

    compare_distributions(train_df)
