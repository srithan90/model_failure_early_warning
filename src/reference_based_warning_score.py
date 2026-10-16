import pandas as pd
import numpy as np
from scipy.stats import ks_2samp

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

RANDOM_SEED = 42
N_REFERENCE_SAMPLES = 30

np.random.seed(RANDOM_SEED)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

reference = pd.read_parquet(
    "data/2013/2013_test.parquet"
)

deployment = pd.read_parquet(
    "data/2014/2014_test.parquet"
)

model_results = pd.read_csv(
    "results/combined_signals_2014.csv"
)

feature_columns = [
    col for col in reference.columns
    if col.startswith("feat_")
]

# Use same 100 features as our earlier drift experiment
selected_features = np.random.choice(
    feature_columns,
    size=100,
    replace=False
)

print("Reference data:", reference.shape)
print("Deployment data:", deployment.shape)

# --------------------------------------------------
# CALCULATE REFERENCE SAMPLE SIGNALS
# --------------------------------------------------

X_reference = reference[feature_columns]

# Load model
import joblib

model = joblib.load(
    "results/baseline_model_2013.pkl"
)

reference_probabilities = model.predict_proba(
    X_reference
)

reference_confidence = np.max(
    reference_probabilities,
    axis=1
)

epsilon = 1e-10

reference_entropy = -np.sum(
    reference_probabilities *
    np.log2(reference_probabilities + epsilon),
    axis=1
)

reference_predictions = model.predict(
    X_reference
)

# --------------------------------------------------
# CREATE NORMAL REFERENCE DISTRIBUTIONS
# --------------------------------------------------

reference_metrics = []

reference_size = len(reference)

for i in range(N_REFERENCE_SAMPLES):

    # Random bootstrap sample from healthy 2013 data
    sample_indices = np.random.choice(
        reference_size,
        size=reference_size,
        replace=True
    )

    sample_confidence = reference_confidence[
        sample_indices
    ]

    sample_entropy = reference_entropy[
        sample_indices
    ]

    sample_predictions = reference_predictions[
        sample_indices
    ]

    # Prediction distribution
    malware_pct = (
        (sample_predictions == 1).mean() * 100
    )

    # Feature drift against the complete reference
    sample_df = reference.iloc[sample_indices]

    ks_values = []

    for feature in selected_features:

        statistic, _ = ks_2samp(
            reference[feature].values,
            sample_df[feature].values
        )

        ks_values.append(statistic)

    reference_metrics.append({
        "mean_confidence":
            sample_confidence.mean(),

        "mean_entropy":
            sample_entropy.mean(),

        "malware_pct":
            malware_pct,

        "mean_ks":
            np.mean(ks_values)
    })

reference_metrics = pd.DataFrame(
    reference_metrics
)

# --------------------------------------------------
# REFERENCE LIMITS
# --------------------------------------------------

# Confidence: unusually LOW is concerning
confidence_lower = np.percentile(
    reference_metrics["mean_confidence"],
    5
)

# Entropy: unusually HIGH is concerning
entropy_upper = np.percentile(
    reference_metrics["mean_entropy"],
    95
)

# Prediction distribution:
# calculate normal absolute deviation from
# the reference prediction distribution
reference_malware_pct = (
    (reference_predictions == 1).mean() * 100
)

prediction_shift_upper = np.percentile(
    abs(
        reference_metrics["malware_pct"] -
        reference_malware_pct
    ),
    95
)

# Feature drift: unusually HIGH KS
ks_upper = np.percentile(
    reference_metrics["mean_ks"],
    95
)

print("\nFROZEN REFERENCE LIMITS")
print("-----------------------")
print(
    f"Confidence lower limit : "
    f"{confidence_lower:.4f}"
)

print(
    f"Entropy upper limit    : "
    f"{entropy_upper:.4f}"
)

print(
    f"Prediction shift limit : "
    f"{prediction_shift_upper:.2f} percentage points"
)

print(
    f"Feature drift KS limit : "
    f"{ks_upper:.6f}"
)

# --------------------------------------------------
# CALCULATE 2014 SIGNALS
# --------------------------------------------------

results = []

for month, group in deployment.groupby(
    "year_month"
):

    X = group[feature_columns]

    probabilities = model.predict_proba(X)

    confidence = np.max(
        probabilities,
        axis=1
    )

    entropy = -np.sum(
        probabilities *
        np.log2(probabilities + epsilon),
        axis=1
    )

    predictions = model.predict(X)

    mean_confidence = confidence.mean()
    mean_entropy = entropy.mean()

    malware_pct = (
        (predictions == 1).mean() * 100
    )

    prediction_shift = abs(
        malware_pct -
        reference_malware_pct
    )

    # Feature drift
    ks_values = []

    for feature in selected_features:

        statistic, _ = ks_2samp(
            reference[feature].values,
            group[feature].values
        )

        ks_values.append(statistic)

    mean_ks = np.mean(ks_values)

    # --------------------------------------------------
    # SIGNAL SCORES
    # --------------------------------------------------

    confidence_score = max(
        0,
        (
            confidence_lower -
            mean_confidence
        ) / confidence_lower
    )

    entropy_score = max(
        0,
        (
            mean_entropy -
            entropy_upper
        ) / entropy_upper
    )

    prediction_score = max(
        0,
        (
            prediction_shift -
            prediction_shift_upper
        ) / (
            prediction_shift_upper + 1e-10
        )
    )

    drift_score = max(
        0,
        (
            mean_ks -
            ks_upper
        ) / (
            ks_upper + 1e-10
        )
    )

    # --------------------------------------------------
    # COMBINED SCORE
    # --------------------------------------------------

    combined_score = (
        0.30 * confidence_score +
        0.30 * entropy_score +
        0.20 * prediction_score +
        0.20 * drift_score
    )

    results.append({
        "month": month,
        "mean_confidence": mean_confidence,
        "mean_entropy": mean_entropy,
        "prediction_shift": prediction_shift,
        "mean_ks": mean_ks,
        "confidence_score": confidence_score,
        "entropy_score": entropy_score,
        "prediction_score": prediction_score,
        "drift_score": drift_score,
        "combined_warning_score": combined_score
    })

results_df = pd.DataFrame(results)

# Add actual F1 ONLY for retrospective evaluation
results_df = results_df.merge(
    model_results[["month", "f1", "recall"]],
    on="month"
)

# --------------------------------------------------
# DISPLAY
# --------------------------------------------------

print("\nREFERENCE-BASED 2014 WARNING SCORES")
print("------------------------------------")

print(
    results_df.to_string(index=False)
)

# --------------------------------------------------
# SAVE
# --------------------------------------------------

results_df.to_csv(
    "results/reference_based_warning_score_2014.csv",
    index=False
)

print("\nResults saved to:")
print(
    "results/reference_based_warning_score_2014.csv"
)