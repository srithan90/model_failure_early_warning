import pandas as pd
import numpy as np
import joblib
from pathlib import Path


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "results/frozen_model_2013_2014_2016.pkl"

REFERENCE_YEARS = [2014, 2016]

N_DRIFT_FEATURES = 100
RANDOM_STATE = 42


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading frozen model...")

model = joblib.load(MODEL_PATH)

print("Frozen model loaded successfully.")


# ============================================================
# LOAD DATA
# ============================================================

data = {}

for year in REFERENCE_YEARS:

    path = Path(
        f"data/{year}/{year}_test.parquet"
    )

    print(f"\nLoading {year} test data...")

    df = pd.read_parquet(path)

    data[year] = df

    print(
        f"{year} data: {df.shape}"
    )


# ============================================================
# FEATURES
# ============================================================

feature_columns = [
    col
    for col in data[2016].columns
    if col.startswith("feat_")
]

print(
    "\nNumber of ML features:",
    len(feature_columns)
)


# ============================================================
# SELECT FEATURES FOR DRIFT ANALYSIS
# ============================================================

rng = np.random.RandomState(
    RANDOM_STATE
)

drift_features = sorted(
    rng.choice(
        feature_columns,
        size=min(
            N_DRIFT_FEATURES,
            len(feature_columns)
        ),
        replace=False
    )
)


# ============================================================
# CALCULATE HEALTH SIGNALS
# ============================================================

all_results = []


for year in REFERENCE_YEARS:

    print("\n")
    print("=" * 60)
    print(f"ANALYSING {year}")
    print("=" * 60)

    df = data[year]

    X = df[feature_columns]

    # --------------------------------------------------------
    # MODEL PREDICTIONS
    # --------------------------------------------------------

    probability = model.predict_proba(X)[:, 1]

    prediction = (
        probability >= 0.5
    ).astype(int)

    df = df.copy()

    df["_probability"] = probability
    df["_prediction"] = prediction


    # --------------------------------------------------------
    # MONTHLY ANALYSIS
    # --------------------------------------------------------

    for month in sorted(
        df["year_month"].astype(str).unique()
    ):

        month_df = df[
            df["year_month"].astype(str) == month
        ]


        probability_month = (
            month_df["_probability"]
        )

        prediction_month = (
            month_df["_prediction"]
        )


        # ====================================================
        # CONFIDENCE
        # ====================================================

        confidence = np.maximum(
            probability_month,
            1 - probability_month
        )

        mean_confidence = (
            confidence.mean()
        )

        low_confidence_pct = (
            (confidence < 0.70).mean()
            * 100
        )


        # ====================================================
        # ENTROPY
        # ====================================================

        entropy = -(
            probability_month
            * np.log2(
                probability_month + 1e-12
            )
            +
            (1 - probability_month)
            * np.log2(
                1 - probability_month + 1e-12
            )
        )

        mean_entropy = (
            entropy.mean()
        )

        high_entropy_pct = (
            (entropy > 0.80).mean()
            * 100
        )


        # ====================================================
        # PREDICTION DISTRIBUTION
        # ====================================================

        predicted_malware_pct = (
            prediction_month.mean()
            * 100
        )


        # ====================================================
        # STORE RESULTS
        # ====================================================

        all_results.append({

            "year": year,

            "month": month,

            "samples": len(month_df),

            "mean_confidence":
                mean_confidence,

            "low_confidence_pct":
                low_confidence_pct,

            "mean_entropy":
                mean_entropy,

            "high_entropy_pct":
                high_entropy_pct,

            "predicted_malware_pct":
                predicted_malware_pct
        })


# ============================================================
# CREATE RESULTS DATAFRAME
# ============================================================

results = pd.DataFrame(
    all_results
)


# ============================================================
# YEAR-BY-YEAR HEALTH REFERENCE SUMMARY
# ============================================================

print("\n")
print("=" * 60)
print("YEAR-BY-YEAR HEALTH REFERENCE SUMMARY")
print("=" * 60)


signals = [

    "mean_confidence",

    "low_confidence_pct",

    "mean_entropy",

    "high_entropy_pct",

    "predicted_malware_pct"
]


summary_rows = []


for year in REFERENCE_YEARS:

    year_data = results[
        results["year"] == year
    ]


    print("\n")
    print("-" * 60)
    print(f"REFERENCE YEAR: {year}")
    print("-" * 60)


    for signal in signals:

        values = year_data[signal]


        row = {

            "year":
                year,

            "signal":
                signal,

            "mean":
                values.mean(),

            "std":
                values.std(),

            "minimum":
                values.min(),

            "maximum":
                values.max(),

            "p05":
                values.quantile(0.05),

            "p95":
                values.quantile(0.95)
        }


        summary_rows.append(
            row
        )


        print(

            f"{signal:25s} "

            f"mean={values.mean():.4f}  "

            f"p05={values.quantile(0.05):.4f}  "

            f"p95={values.quantile(0.95):.4f}"

        )


# ============================================================
# CREATE SUMMARY DATAFRAME
# ============================================================

summary = pd.DataFrame(
    summary_rows
)


# ============================================================
# SAVE RESULTS
# ============================================================

Path("results").mkdir(
    exist_ok=True
)


results.to_csv(
    "results/healthy_reference_monthly.csv",
    index=False
)


summary.to_csv(
    "results/healthy_reference_summary.csv",
    index=False
)


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n")
print("=" * 60)
print("FILES SAVED SUCCESSFULLY")
print("=" * 60)

print(
    "results/healthy_reference_monthly.csv"
)

print(
    "results/healthy_reference_summary.csv"
)