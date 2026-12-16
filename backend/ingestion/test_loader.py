
from backend.ingestion.unsw_loader import load_unsw_dataset


train_df, test_df = load_unsw_dataset()

print("\nTraining dataset sample:")
print(train_df.head())

print("\nTesting dataset sample:")
print(test_df.head())
