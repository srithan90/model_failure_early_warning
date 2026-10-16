import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "results/frozen_model_2013_2014_2016.pkl"

REFERENCE_YEAR = 2016

FINAL_YEARS = [2019, 2023, 2024]

N_DRIFT_FEATURES = 100

RANDOM_STATE = 42

CONFIDENCE_THRESHOLD = 0.8358

ENTROPY_THRESHOLD = 0.3736

PREDICTION_SHIFT_THRESHOLD = 20.0

KS_THRESHOLD = 0.0200

REFERENCE_RECALL = 0.9259

DEGRADATION_THRESHOLD = (
    REFERENCE_RECALL - 0.10
)

MINIMUM_POSITIVE_SAMPLES = 30


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading frozen model...")

model = joblib.load(
    MODEL_PATH
)

print(
    "Frozen model loaded successfully."
)


# ============================================================
# LOAD REFERENCE DATA
# ============================================================

print(
    f"\nLoading reference data: {REFERENCE_YEAR}"
)

reference_path = Path(
    f"data/{REFERENCE_YEAR}/{REFERENCE_YEAR}_test.parquet"
)

reference_df = pd.read_parquet(
    reference_path
)

print(
    f"Reference data shape: "
    f"{reference_df.shape}"
)


# ============================================================
# LOAD FINAL TEST DATA
# ============================================================

final_data = {}

for year in FINAL_YEARS:

    print(
        f"\nLoading final test data: {year}"
    )

    path = Path(
        f"data/{year}/{year}_test.parquet"
    )

    df = pd.read_parquet(
        path
    )

    final_data[year] = df

    print(
        f"{year} data shape: "
        f"{df.shape}"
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
# SELECT DRIFT FEATURES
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
    "Features selected for drift:",
    len(drift_features)
)


# ============================================================
# REFERENCE MODEL OUTPUTS
# ============================================================

print(
    "\nCalculating 2016 reference outputs..."
)

X_reference = reference_df[
    feature_columns
]

reference_probability = (
    model.predict_proba(
        X_reference
    )[:, 1]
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
    reference_prediction.mean()
    * 100
)

reference_features = (
    reference_df[
        drift_features
    ]
)


print(
    f"Reference confidence: "
    f"{reference_confidence.mean():.4f}"
)

print(
    f"Reference entropy: "
    f"{reference_entropy.mean():.4f}"
)

print(
    f"Reference predicted malware: "
    f"{reference_predicted_malware_pct:.2f}%"
)


# ============================================================
# ANALYSE FINAL YEARS
# ============================================================

all_results = []


for year in FINAL_YEARS:

    print("\n")
    print("=" * 60)
    print(
        f"ANALYSING FINAL YEAR {year}"
    )
    print("=" * 60)

    df = final_data[year].copy()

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

    df["_probability"] = probability

    df["_prediction"] = prediction


    # --------------------------------------------------------
    # MONTHS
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

        y_true = (
            month_df["label"]
        )

        y_pred = (
            prediction_month
        )


        # ====================================================
        # PERFORMANCE
        # ====================================================

        positive_samples = (
            y_true == 1
        ).sum()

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
            (
                confidence
                < 0.70
            ).mean()
            * 100
        )


        # ====================================================
        # ENTROPY
        # ====================================================

        entropy = -(
            probability_month
            * np.log2(
                probability_month
                + 1e-12
            )
            +
            (1 - probability_month)
            * np.log2(
                1 - probability_month
                + 1e-12
            )
        )

        mean_entropy = (
            entropy.mean()
        )

        high_entropy_pct = (
            (
                entropy
                > 0.80
            ).mean()
            * 100
        )


        # ====================================================
        # PREDICTION DISTRIBUTION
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

        month_features = (
            month_df[
                drift_features
            ]
        )

        ks_values = []

        significant_features = 0


        for feature in drift_features:

            reference_values = (
                reference_features[
                    feature
                ]
            )

            current_values = (
                month_features[
                    feature
                ]
            )

            statistic, p_value = (
                ks_2samp(
                    reference_values,
                    current_values
                )
            )

            ks_values.append(
                statistic
            )

            if (
                p_value
                < 0.05
            ):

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
        # WARNING SIGNALS
        # ====================================================

        low_confidence_signal = (
            mean_confidence
            < CONFIDENCE_THRESHOLD
        )

        high_entropy_signal = (
            mean_entropy
            > ENTROPY_THRESHOLD
        )

        prediction_shift_signal = (
            prediction_distribution_shift
            >= PREDICTION_SHIFT_THRESHOLD
        )

        feature_drift_signal = (
            mean_ks
            >= KS_THRESHOLD
        )


        # ====================================================
        # COUNT SIGNALS
        # ====================================================

        abnormal_signal_count = sum([

            low_confidence_signal,

            high_entropy_signal,

            prediction_shift_signal,

            feature_drift_signal

        ])


        # ====================================================
        # WARNING LEVEL
        # ====================================================

        if (
            abnormal_signal_count
            >= 3
        ):

            raw_warning = (
                "Possible Model Failure"
            )

        elif (
            abnormal_signal_count
            == 2
        ):

            raw_warning = (
                "Warning"
            )

        else:

            raw_warning = (
                "Healthy"
            )


        # ====================================================
        # ACTUAL DEGRADATION
        # ====================================================

        actual_degradation = (

            positive_samples
            >=
            MINIMUM_POSITIVE_SAMPLES

            and

            recall
            <
            DEGRADATION_THRESHOLD
        )


        # ====================================================
        # STORE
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
                significant_feature_pct,

            "low_confidence_signal":
                low_confidence_signal,

            "high_entropy_signal":
                high_entropy_signal,

            "prediction_shift_signal":
                prediction_shift_signal,

            "feature_drift_signal":
                feature_drift_signal,

            "abnormal_signal_count":
                abnormal_signal_count,

            "raw_warning":
                raw_warning,

            "actual_degradation":
                actual_degradation
        })


# ============================================================
# CREATE RESULTS DATAFRAME
# ============================================================

results = pd.DataFrame(
    all_results
)


# ============================================================
# SORT CHRONOLOGICALLY
# ============================================================

results["date"] = pd.to_datetime(
    results["month"].astype(str)
)

results = results.sort_values(
    "date"
).reset_index(drop=True)


# ============================================================
# PERSISTENCE
# ============================================================

results["persistent_warning"] = "No"


for i in range(1, len(results)):

    current_date = (
        results.loc[i, "date"]
    )

    previous_date = (
        results.loc[i - 1, "date"]
    )

    current_warning = (
        results.loc[
            i,
            "abnormal_signal_count"
        ] >= 2
    )

    previous_warning = (
        results.loc[
            i - 1,
            "abnormal_signal_count"
        ] >= 2
    )


    month_difference = (

        (
            current_date.year
            -
            previous_date.year
        )
        * 12

        +

        (
            current_date.month
            -
            previous_date.month
        )
    )


    if (

        current_warning

        and

        previous_warning

        and

        month_difference == 1

    ):

        results.loc[
            i,
            "persistent_warning"
        ] = "Yes"


# ============================================================
# FINAL EVALUATION METRICS
# ============================================================

print("\n")
print("=" * 60)
print("FINAL EVALUATION")
print("=" * 60)


for year in FINAL_YEARS:

    year_results = results[
        results["year"] == year
    ]

    degradation_months = (
        year_results[
            "actual_degradation"
        ]
    )

    warning_months = (
        year_results[
            "abnormal_signal_count"
        ] >= 2
    )

    persistent_months = (
        year_results[
            "persistent_warning"
        ]
        == "Yes"
    )


    print("\n")
    print(
        "-" * 60
    )

    print(
        f"YEAR: {year}"
    )

    print(
        f"Total months: "
        f"{len(year_results)}"
    )

    print(
        f"Actual degradation months: "
        f"{degradation_months.sum()}"
    )

    print(
        f"Warning months: "
        f"{warning_months.sum()}"
    )

    print(
        f"Persistent warning months: "
        f"{persistent_months.sum()}"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

Path("results").mkdir(
    exist_ok=True
)

output_file = (
    "results/final_evaluation_results.csv"
)

results.to_csv(
    output_file,
    index=False
)


# ============================================================
# DISPLAY FINAL RESULTS
# ============================================================

display_columns = [

    "year",

    "month",

    "positive_samples",

    "recall",

    "f1",

    "mean_confidence",

    "mean_entropy",

    "prediction_distribution_shift",

    "mean_ks",

    "significant_feature_pct",

    "abnormal_signal_count",

    "raw_warning",

    "persistent_warning",

    "actual_degradation"
]


print("\n")
print("=" * 60)
print("FINAL MONTHLY RESULTS")
print("=" * 60)

print(
    results[
        display_columns
    ].to_string(
        index=False
    )
)


# ============================================================
# FINISHED
# ============================================================

print("\n")
print("=" * 60)
print("FINAL EVALUATION COMPLETE")
print("=" * 60)

print(
    f"Saved to: {output_file}"
)