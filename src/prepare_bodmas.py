import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

DATA_DIR = Path("data/BODMAS")

NPZ_FILE = DATA_DIR / "bodmas.npz"
METADATA_FILE = DATA_DIR / "bodmas_metadata.csv"


# ============================================================
# LOAD DATA
# ============================================================

print("Loading BODMAS...")

data = np.load(NPZ_FILE)

X = data["X"]
y = data["y"]

metadata = pd.read_csv(METADATA_FILE)

print(f"Total samples: {len(X)}")
print(f"Features: {X.shape[1]}")


# ============================================================
# PROCESS TIMESTAMPS
# ============================================================

metadata["timestamp"] = pd.to_datetime(
    metadata["timestamp"],
    format="mixed",
    errors="coerce",
    utc=True
)


# Make sure metadata and feature arrays are aligned
if len(metadata) != len(X):
    raise ValueError(
        "Metadata and feature array have different numbers of samples."
    )


# ============================================================
# SELECT YEARS
# ============================================================

years = metadata["timestamp"].dt.year

train_mask = years == 2019
deployment_mask = years == 2020


X_train = X[train_mask.values]
y_train = y[train_mask.values]

X_deployment = X[deployment_mask.values]
y_deployment = y[deployment_mask.values]

metadata_train = metadata[train_mask].copy()
metadata_deployment = metadata[deployment_mask].copy()


# ============================================================
# PRINT SUMMARY
# ============================================================

print("\n2019 TRAINING DATA")
print("------------------")
print("Samples:", len(X_train))
print("Features:", X_train.shape[1])
print("Benign:", np.sum(y_train == 0))
print("Malware:", np.sum(y_train == 1))


print("\n2020 DEPLOYMENT DATA")
print("--------------------")
print("Samples:", len(X_deployment))
print("Features:", X_deployment.shape[1])
print("Benign:", np.sum(y_deployment == 0))
print("Malware:", np.sum(y_deployment == 1))


# ============================================================
# SAVE
# ============================================================

train_file = DATA_DIR / "train_2019.npz"
deployment_file = DATA_DIR / "deployment_2020.npz"

np.savez_compressed(
    train_file,
    X=X_train,
    y=y_train
)

np.savez_compressed(
    deployment_file,
    X=X_deployment,
    y=y_deployment
)


# Save deployment metadata for monthly monitoring
metadata_deployment.to_csv(
    DATA_DIR / "deployment_2020_metadata.csv",
    index=False
)


print("\nFiles created:")
print(train_file)
print(deployment_file)
print(DATA_DIR / "deployment_2020_metadata.csv")

print("\nBODMAS preparation completed.")