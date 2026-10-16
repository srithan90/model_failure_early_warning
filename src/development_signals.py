import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from scipy.stats import ks_2samp
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "results/frozen_model_2013_2014_2016.pkl"

REFERENCE_YEAR = 2016

DEVELOPMENT_YEARS = [2017, 2018]

N_DRIFT_FEATURES = 100

RANDOM_STATE = 42

CONFIDENCE_THRESHOLD = 0.70

ENTROPY_THRESHOLD = 0.80

KS_SIGNIFICANCE = 0.05


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading frozen model...")

model = joblib.load(MODEL_PATH)

print("Frozen model loaded successfully.")


# ============================================================
# LOAD REFERENCE DATA
# ============================================================

reference_path = Path(
    f"data/{REFERENCE_YEAR}/{REFERENCE_YEAR}_test.parquet"
)

print(
    f"\nLoading reference data: {REFERENCE_YEAR}"
)

reference_df = pd.read_parquet(
    reference_path
)

print(
    f"Reference data shape: {reference_df.shape}"
)


# ============================================================
# LOAD DEVELOPMENT DATA
# ============================================================

development_data = {}

for year in DEVELOPMENT_YEARS:

    path = Path(
        f"data/{year}/{year}_test.parquet"
    )

    print(
        f"\nLoading development data: {year}"
    )

    df = pd.read_parquet(path)

    development_data[year] = df

    print(
        f"{year} data shape: {df.shape}"
    )


# ============================================================
# FEATURE COLUMNS
# ============================================================

feature_columns = [
    col
    for col in reference_df.columns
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

print(
    "Features selected for drift analysis:",
    len(drift_features)
)


# ============================================================
# REFERENCE MODEL OUTPUTS
# ============================================================

print("\nCalculating reference model outputs...")

X_reference = reference_df[
    feature_columns
]

reference_probability = (
    model.predict_proba(X_reference)[:, 1]
)

reference_prediction = (
    reference_probability >= 0.5
).astype(int)


# ============================================================
# REFERENCE HEALTH SIGNALS
# ============================================================

reference_confidence = np.maximum(
    reference_probability,
    1 - reference_probability
)

reference_entropy = -(
    reference_probability
    * np.log2(
        reference_probability + 1e-12
    )
    +
    (1 - reference_probability)
    * np.log2(
        1 - reference_probability + 1e-12
    )
)

reference_predicted_malware_pct = (
    reference_prediction.mean() * 100
)


print(
    f"Reference mean confidence: "
    f"{reference_confidence.mean():.4f}"
)

print(
    f"Reference mean entropy: "
    f"{reference_entropy.mean():.4f}"
)

print(
    f"Reference predicted malware %: "
    f"{reference_predicted_malware_pct:.2f}%"
)


# ============================================================
# REFERENCE FEATURE DATA
# ============================================================

reference_features = reference_df[
    drift_features
]


# ============================================================
# DEVELOPMENT ANALYSIS
# ============================================================

all_results = []


for year in DEVELOPMENT_YEARS:

    print("\n")
    print("=" * 60)
    print(f"ANALYSING DEVELOPMENT YEAR {year}")
    print("=" * 60)

    df = development_data[year]

    X = df[
        feature_columns
    ]

    # --------------------------------------------------------
    # MODEL PREDICTIONS
    # --------------------------------------------------------

    probability = (
        model.predict_proba(X)[:, 1]
    )

    prediction = (
        probability >= 0.5
    ).astype(int)


    # --------------------------------------------------------
    # ADD PREDICTIONS
    # --------------------------------------------------------

    df = df.copy()

    df["_probability"] = probability

    df["_prediction"] = prediction


    # --------------------------------------------------------
    # MONTHLY ANALYSIS
    # --------------------------------------------------------

    months = sorted(
        df["year_month"]
        .astype(str)
        .unique()
    )


    for month in months:

        print(
            f"Processing {month}..."
        )

        month_df = df[
            df["year_month"].astype(str)
            == month
        ]


        probability_month = (
            month_df["_probability"]
        )

        prediction_month = (
            month_df["_prediction"]
        )


        # ====================================================
        # ACTUAL LABELS
        # ====================================================

        y_true = month_df["label"]

        y_pred = prediction_month


        positive_samples = (
            (y_true == 1).sum()
        )


        # ====================================================
        # PERFORMANCE
        # ====================================================

        accuracy = accuracy_score(
            y_true,
            y_pred
        )

        precision = precision_score(
            y_true,
            y_pred,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            y_pred,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            y_pred,
            zero_division=0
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
            (confidence < CONFIDENCE_THRESHOLD)
            .mean()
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
            (entropy > ENTROPY_THRESHOLD)
            .mean()
            * 100
        )


        # ====================================================
        # PREDICTION DISTRIBUTION SHIFT
        # ====================================================

        predicted_malware_pct = (
            prediction_month.mean()
            * 100
        )

        prediction_distribution_shift = abs(
            predicted_malware_pct
            -
            reference_predicted_malware_pct
        )


        # ====================================================
        # FEATURE DRIFT
        # ====================================================

        month_features = month_df[
            drift_features
        ]

        ks_values = []

        significant_features = 0

        for feature in drift_features:

            reference_values = (
                reference_features[feature]
            )

            current_values = (
                month_features[feature]
            )

            statistic, p_value = ks_2samp(
                reference_values,
                current_values
            )

            ks_values.append(
                statistic
            )

            if p_value < KS_SIGNIFICANCE:

                significant_features += 1


        mean_ks = np.mean(
            ks_values
        )

        median_ks = np.median(
            ks_values
        )

        significant_feature_pct = (
            significant_features
            /
            len(drift_features)
            *
            100
        )


        # ====================================================
        # STORE RESULTS
        # ====================================================

        all_results.append({

            "year":
                year,

            "month":
                month,

            "samples":
                len(month_df),

            "positive_samples":
                positive_samples,

            "accuracy":
                accuracy,

            "precision":
                precision,

            "recall":
                recall,

            "f1":
                f1,

            "mean_confidence":
                mean_confidence,

            "low_confidence_pct":
                low_confidence_pct,

            "mean_entropy":
                mean_entropy,

            "high_entropy_pct":
                high_entropy_pct,

            "predicted_malware_pct":
                predicted_malware_pct,

            "prediction_distribution_shift":
                prediction_distribution_shift,

            "mean_ks":
                mean_ks,

            "median_ks":
                median_ks,

            "significant_feature_pct":
                significant_feature_pct
        })


# ============================================================
# CREATE RESULTS DATAFRAME
# ============================================================

results = pd.DataFrame(
    all_results
)


# ============================================================
# SAVE RESULTS
# ============================================================

Path("results").mkdir(
    exist_ok=True
)

output_path = (
    "results/development_signals.csv"
)

results.to_csv(
    output_path,
    index=False
)


# ============================================================
# PRINT SUMMARY
# ============================================================

print("\n")
print("=" * 60)
print("DEVELOPMENT SIGNALS COMPLETE")
print("=" * 60)

print(
    f"Total monthly observations: "
    f"{len(results)}"
)

print(
    f"Saved to: {output_path}"
)


# ============================================================
# DISPLAY IMPORTANT COLUMNS
# ============================================================

display_columns = [

    "year",

    "month",

    "samples",

    "positive_samples",

    "recall",

    "f1",

    "mean_confidence",

    "mean_entropy",

    "prediction_distribution_shift",

    "mean_ks",

    "significant_feature_pct"
]


print("\nDevelopment results:\n")

print(
    results[
        display_columns
    ].to_string(
        index=False
    )
)