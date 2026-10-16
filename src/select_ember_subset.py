import os
import numpy as np
import pandas as pd
import ember

DATA_DIR = "data/EMBER/ember2018"
OUTPUT_DIR = "data/EMBER/working"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# 1. Read metadata
# --------------------------------------------------
metadata = ember.read_metadata(DATA_DIR)
metadata["appeared"] = metadata["appeared"].astype(str)

# Keep labeled 2018 samples
metadata = metadata[
    (metadata["label"] != -1) &
    (metadata["appeared"].str.startswith("2018"))
].copy()

print("Total labeled 2018 samples:", len(metadata))

# --------------------------------------------------
# 2. Select 5,000 benign + 5,000 malware per month
# --------------------------------------------------
selected_parts = []

for month in pd.period_range("2018-01", "2018-12", freq="M"):

    month = str(month)
    part = metadata[metadata["appeared"] == month]

    benign = part[part["label"] == 0].sample(
        n=5000,
        random_state=42
    )

    malware = part[part["label"] == 1].sample(
        n=5000,
        random_state=42
    )

    month_selected = pd.concat([benign, malware])

    # January-June = reference
    # July-December = deployment
    if month <= "2018-06":
        month_selected["period"] = "reference"
    else:
        month_selected["period"] = "deployment"

    selected_parts.append(month_selected)

selected = pd.concat(selected_parts).reset_index()

print("\nSelected samples:", len(selected))

print("\nPeriod counts:")
print(selected["period"].value_counts())

print("\nMonthly counts:")
print(selected.groupby(["appeared", "label"]).size())

# --------------------------------------------------
# 3. Load vectorized data
# --------------------------------------------------
X_train = np.memmap(
    os.path.join(DATA_DIR, "X_train.dat"),
    dtype=np.float32,
    mode="r",
    shape=(800000, 2381)
)

X_test = np.memmap(
    os.path.join(DATA_DIR, "X_test.dat"),
    dtype=np.float32,
    mode="r",
    shape=(200000, 2381)
)

# --------------------------------------------------
# 4. Build correct vector positions
# --------------------------------------------------
# Read ORIGINAL metadata again.
# Its row order corresponds to the vectorized files.

all_metadata = ember.read_metadata(DATA_DIR)
all_metadata["appeared"] = all_metadata["appeared"].astype(str)

# Training rows:
train_meta = all_metadata[
    all_metadata["subset"] == "train"
]

# Test rows:
test_meta = all_metadata[
    all_metadata["subset"] == "test"
]

# Create dictionaries:
# original metadata index -> vector row
train_lookup = {
    original_index: position
    for position, original_index
    in enumerate(train_meta.index)
}

test_lookup = {
    original_index: position
    for position, original_index
    in enumerate(test_meta.index)
}

# --------------------------------------------------
# 5. Extract selected vectors
# --------------------------------------------------
X_reference = []
y_reference = []

X_deployment = []
y_deployment = []

for _, row in selected.iterrows():

    original_index = row["index"]

    if row["subset"] == "train":

        position = train_lookup[original_index]
        x = X_train[position]

    else:

        position = test_lookup[original_index]
        x = X_test[position]

    if row["period"] == "reference":

        X_reference.append(x)
        y_reference.append(row["label"])

    else:

        X_deployment.append(x)
        y_deployment.append(row["label"])

# Convert to arrays
X_reference = np.asarray(
    X_reference,
    dtype=np.float32
)

y_reference = np.asarray(
    y_reference,
    dtype=np.int8
)

X_deployment = np.asarray(
    X_deployment,
    dtype=np.float32
)

y_deployment = np.asarray(
    y_deployment,
    dtype=np.int8
)

# --------------------------------------------------
# 6. Save
# --------------------------------------------------
np.save(
    os.path.join(OUTPUT_DIR, "X_reference.npy"),
    X_reference
)

np.save(
    os.path.join(OUTPUT_DIR, "y_reference.npy"),
    y_reference
)

np.save(
    os.path.join(OUTPUT_DIR, "X_deployment.npy"),
    X_deployment
)

np.save(
    os.path.join(OUTPUT_DIR, "y_deployment.npy"),
    y_deployment
)

# Save selected metadata
selected.to_csv(
    os.path.join(OUTPUT_DIR, "metadata.csv"),
    index=False
)

# --------------------------------------------------
# 7. Final verification
# --------------------------------------------------
print("\n----------------------------------------")
print("EMBER SUBSET CREATION COMPLETE")
print("----------------------------------------")

print("X_reference:", X_reference.shape)
print("y_reference:", y_reference.shape)

print("X_deployment:", X_deployment.shape)
print("y_deployment:", y_deployment.shape)

print("\nReference labels:")
print(pd.Series(y_reference).value_counts())

print("\nDeployment labels:")
print(pd.Series(y_deployment).value_counts())