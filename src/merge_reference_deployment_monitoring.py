import os
import shutil
import pandas as pd

RESULTS = "results"

MODELS = [
    "random_forest",
    "logistic_regression",
    "xgboost",
    "lightgbm"
]

DATASETS = ["bodmas", "ember"]


for dataset in DATASETS:

    print("\n" + "=" * 70)
    print(f"{dataset.upper()} — MERGING REFERENCE + DEPLOYMENT")
    print("=" * 70)

    for model in MODELS:

        reference_file = os.path.join(
            RESULTS,
            f"{dataset}_{model}_reference_monthly_monitoring.csv"
        )

        deployment_file = os.path.join(
            RESULTS,
            f"{dataset}_{model}_monthly_monitoring.csv"
        )

        if not os.path.exists(reference_file):
            print(f"Missing reference: {reference_file}")
            continue

        if not os.path.exists(deployment_file):
            print(f"Missing deployment: {deployment_file}")
            continue

        reference_df = pd.read_csv(reference_file)
        deployment_df = pd.read_csv(deployment_file)

        # Backup original deployment-only file
        backup_file = deployment_file.replace(
            ".csv",
            "_deployment_only_backup.csv"
        )

        if not os.path.exists(backup_file):
            shutil.copy2(
                deployment_file,
                backup_file
            )

        # Combine
        combined = pd.concat(
            [reference_df, deployment_df],
            ignore_index=True
        )

        combined["month"] = pd.to_datetime(
            combined["month"]
        )

        combined = (
            combined
            .sort_values("month")
            .reset_index(drop=True)
        )

        combined["month"] = (
            combined["month"]
            .dt.strftime("%Y-%m")
        )

        combined.to_csv(
            deployment_file,
            index=False
        )

        print(
            f"{model}: "
            f"{len(reference_df)} reference + "
            f"{len(deployment_df)} deployment = "
            f"{len(combined)} total rows"
        )

print("\n" + "=" * 70)
print("MERGE COMPLETE")
print("=" * 70)