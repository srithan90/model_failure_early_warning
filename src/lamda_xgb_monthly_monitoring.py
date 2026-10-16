from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from scipy.stats import entropy, ks_2samp
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_FILE = Path(
    "results/lamda_xgboost.pkl"
)

REFERENCE_FILE = Path(
    "data/2016/2016_test.parquet"
)

DEPLOYMENT_YEARS = [
    2017,
    2018,
    2019,
    2023,
    2024
]


OUTPUT_FILE = Path(
    "results/lamda_xgboost_monthly_monitoring.csv"
)


# ============================================================
# LOAD MODEL
# ============================================================

print(
    "Loading frozen LAMDA XGBoost..."
)

model = joblib.load(
    MODEL_FILE
)


# ============================================================
# LOAD REFERENCE DATA
# ============================================================

print(
    "Loading reference data..."
)

reference = pd.read_parquet(
    REFERENCE_FILE
)

feature_names = model.feature_names_in_

X_reference = reference[
    feature_names
]

y_reference = reference["label"]


# ============================================================
# REFERENCE PREDICTIONS
# ============================================================

reference_pred = model.predict(
    X_reference
)

reference_proba = model.predict_proba(
    X_reference
)[:, 1]


reference_confidence = np.maximum(
    reference_proba,
    1 - reference_proba
)


reference_entropy = -(
    reference_proba
    * np.log2(
        np.clip(
            reference_proba,
            1e-10,
            1
        )
    )
    +
    (1 - reference_proba)
    * np.log2(
        np.clip(
            1 - reference_proba,
            1e-10,
            1
        )
    )
)


reference_malware_pct = (
    reference_pred.mean()
    * 100
)


print()
print(
    f"Reference samples: {len(reference)}"
)

print(
    f"Features: {len(feature_names)}"
)

print(
    f"Reference prediction malware %: "
    f"{reference_malware_pct:.4f}"
)

print(
    f"Reference mean confidence: "
    f"{reference_confidence.mean():.4f}"
)

print(
    f"Reference mean entropy: "
    f"{reference_entropy.mean():.4f}"
)


# ============================================================
# CALCULATE FEATURE DRIFT
# ============================================================

def calculate_feature_drift(
    X_reference,
    X_current
):

    ks_values = []

    for column in X_reference.columns:

        ref_values = X_reference[column].values

        current_values = X_current[column].values

        try:

            statistic, _ = ks_2samp(
                ref_values,
                current_values
            )

            ks_values.append(
                statistic
            )

        except Exception:

            ks_values.append(
                np.nan
            )


    ks_values = np.array(
        ks_values
    )

    return (
        np.nanmean(ks_values),
        np.nanmedian(ks_values),
        np.mean(
            ks_values > 0.05
        ) * 100
    )


# ============================================================
# PROCESS MONTHLY DEPLOYMENT DATA
# ============================================================

all_results = []


for year in DEPLOYMENT_YEARS:

    file = Path(
        f"data/{year}/{year}_test.parquet"
    )

    if not file.exists():

        print(
            f"Skipping {year}: file not found"
        )

        continue


    print()
    print(
        f"Loading {year}..."
    )


    df = pd.read_parquet(
        file
    )


    df["date"] = pd.to_datetime(
        df["year_month"],
        errors="coerce"
    )


    df["month_period"] = (
        df["date"]
        .dt.to_period("M")
    )


    for month, group in df.groupby(
        "month_period"
    ):

        print(
            f"Processing {month}..."
        )


        X_current = group[
            feature_names
        ]

        y_current = group[
            "label"
        ]


        # ----------------------------------------------------
        # Predictions
        # ----------------------------------------------------

        y_pred = model.predict(
            X_current
        )

        probabilities = model.predict_proba(
            X_current
        )[:, 1]


        # ----------------------------------------------------
        # Confidence
        # ----------------------------------------------------

        confidence = np.maximum(
            probabilities,
            1 - probabilities
        )


        # ----------------------------------------------------
        # Entropy
        # ----------------------------------------------------

        entropy_values = -(
            probabilities
            * np.log2(
                np.clip(
                    probabilities,
                    1e-10,
                    1
                )
            )
            +
            (1 - probabilities)
            * np.log2(
                np.clip(
                    1 - probabilities,
                    1e-10,
                    1
                )
            )
        )


        # ----------------------------------------------------
        # Performance
        # ----------------------------------------------------

        accuracy = accuracy_score(
            y_current,
            y_pred
        )

        precision = precision_score(
            y_current,
            y_pred,
            zero_division=0
        )

        recall = recall_score(
            y_current,
            y_pred,
            zero_division=0
        )

        f1 = f1_score(
            y_current,
            y_pred,
            zero_division=0
        )


        # ----------------------------------------------------
        # Prediction distribution
        # ----------------------------------------------------

        predicted_malware_pct = (
            y_pred.mean()
            * 100
        )


        prediction_shift_pct = abs(
            predicted_malware_pct
            - reference_malware_pct
        )


        # ----------------------------------------------------
        # Feature drift
        # ----------------------------------------------------

        mean_ks, median_ks, significant_features_pct = (
            calculate_feature_drift(
                X_reference,
                X_current
            )
        )


        # ----------------------------------------------------
        # Store
        # ----------------------------------------------------

        all_results.append(
            {
                "month": str(month),

                "samples": len(group),

                "accuracy": accuracy,

                "precision": precision,

                "recall": recall,

                "f1": f1,

                "mean_confidence": confidence.mean(),

                "low_confidence_pct": (
                    np.mean(
                        confidence < 0.70
                    ) * 100
                ),

                "mean_entropy": entropy_values.mean(),

                "high_entropy_pct": (
                    np.mean(
                        entropy_values > 0.80
                    ) * 100
                ),

                "predicted_malware_pct":
                    predicted_malware_pct,

                "prediction_shift_pct":
                    prediction_shift_pct,

                "mean_ks":
                    mean_ks,

                "median_ks":
                    median_ks,

                "significant_features_pct":
                    significant_features_pct
            }
        )


# ============================================================
# SAVE RESULTS
# ============================================================

results = pd.DataFrame(
    all_results
)


results["month"] = pd.to_datetime(
    results["month"]
)


results = results.sort_values(
    "month"
)


OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)


results.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# DISPLAY
# ============================================================

print()
print("=" * 70)

print(
    "LAMDA + XGBOOST MONTHLY MONITORING COMPLETED"
)

print("=" * 70)

print()

print(
    results.to_string(
        index=False
    )
)

print()

print(
    "Saved to:"
)

print(
    OUTPUT_FILE
)