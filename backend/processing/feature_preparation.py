# Target
TARGET = "label"

# Columns to exclude from input
DROP_COLUMNS = ["id", "label", "attack_cat"]

# Categorical input features
CATEGORICAL_FEATURES = [
    "proto",
    "service",
    "state"
]
