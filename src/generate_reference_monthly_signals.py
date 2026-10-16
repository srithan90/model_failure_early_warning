import os
import time
import joblib
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# COMMON SIGNAL CALCULATION
# ============================================================

def calculate_model_monthly_signals(
    model_name,
    model,
    X_reference,
    y_reference,
    reference_months,
    reference_pred_malware_pct,
    feature_drift_df
):
    print("\n" + "=" * 70)
    print(f"{model_name.upper()} — REFERENCE MONTHLY SIGNALS")
    print("=" * 70)

    ref_prob = model.predict_proba(X_reference)[:, 1]
    ref_pred = (ref_prob >= 0.5).astype(int)

    ref_confidence = np.maximum(ref_prob, 1 - ref_prob)

    ref_entropy = -(
        ref_prob * np.log2(np.clip(ref_prob, 1e-12, 1))
        +
        (1 - ref_prob) * np.log2(
            np.clip(1 - ref_prob, 1e-12, 1)
        )
    )

    reference_confidence = np.mean(ref_confidence)
    reference_entropy = np.mean(ref_entropy)

    results = []

    for month in sorted(reference_months["month"].unique()):

        mask = reference_months["month"].values == month

        X_month = X_reference[mask]
        y_month = y_reference[mask]

        prob = model.predict_proba(X_month)[:, 1]
        pred = (prob >= 0.5).astype(int)

        confidence = np.maximum(prob, 1 - prob)

        entropy = -(
            prob * np.log2(np.clip(prob, 1e-12, 1))
            +
            (1 - prob) * np.log2(
                np.clip(1 - prob, 1e-12, 1)
            )
        )

        accuracy = accuracy_score(y_month, pred)
        precision = precision_score(
            y_month, pred, zero_division=0
        )
        recall = recall_score(
            y_month, pred, zero_division=0
        )
        f1 = f1_score(
            y_month, pred, zero_division=0
        )

        mean_confidence = np.mean(confidence)
        mean_entropy = np.mean(entropy)

        predicted_malware_pct = np.mean(pred) * 100

        prediction_shift_pct = abs(
            predicted_malware_pct -
            reference_pred_malware_pct
        )

        drift_row = feature_drift_df[
            feature_drift_df["month"] == month
        ].iloc[0]

        results.append({
            "model": model_name,
            "month": month,
            "samples": len(y_month),

            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,

            "mean_confidence": mean_confidence,
            "low_confidence_pct":
                np.mean(confidence < 0.5) * 100,

            "mean_entropy": mean_entropy,
            "high_entropy_pct":
                np.mean(entropy > 0.5) * 100,

            "predicted_malware_pct":
                predicted_malware_pct,

            "prediction_shift_pct":
                prediction_shift_pct,

            "mean_ks":
                drift_row["mean_ks"],

            "median_ks":
                drift_row["median_ks"],

            "significant_features_pct":
                drift_row["significant_features_pct"],

            "reference_confidence":
                reference_confidence,

            "reference_entropy":
                reference_entropy,

            "reference_predicted_malware_pct":
                reference_pred_malware_pct
        })

        print(
            f"{month} | "
            f"Samples={len(y_month)} | "
            f"Recall={recall:.4f} | "
            f"F1={f1:.4f} | "
            f"Confidence={mean_confidence:.4f} | "
            f"Entropy={mean_entropy:.4f} | "
            f"KS={drift_row['mean_ks']:.6f} | "
            f"Shift={prediction_shift_pct:.2f}%"
        )

    return pd.DataFrame(results)


# ============================================================
# BODMAS
# ============================================================

def process_bodmas():

    print("\n\n" + "#" * 80)
    print("BODMAS — GENERATING 2019 REFERENCE SIGNALS")
    print("#" * 80)

    train_file = "data/BODMAS/train_2019.npz"
    metadata_file = "data/BODMAS/bodmas_metadata.csv"

    data = np.load(train_file)

    X = data["X"]
    y = data["y"]

    print("BODMAS training/reference data:", X.shape, y.shape)

    metadata = pd.read_csv(metadata_file)

    print("Metadata columns:")
    print(metadata.columns.tolist())

    # --------------------------------------------------------
    # Find timestamp column
    # --------------------------------------------------------

    possible_date_columns = [
        "timestamp",
        "date",
        "datetime",
        "appeared",
        "first_seen"
    ]

    date_column = None

    for col in possible_date_columns:
        if col in metadata.columns:
            date_column = col
            break

    if date_column is None:
        raise ValueError(
            "Could not find BODMAS date/timestamp column. "
            f"Available columns: {metadata.columns.tolist()}"
        )

    metadata[date_column] = pd.to_datetime(
        metadata[date_column],
        format="mixed",
        errors="coerce",
        utc=True
    )

    # --------------------------------------------------------
    # Select 2019 rows
    # --------------------------------------------------------

    reference_meta = metadata[
        metadata[date_column].dt.year == 2019
    ].copy()

    print(
        "2019 metadata rows:",
        len(reference_meta)
    )

    if len(reference_meta) != len(X):
        raise ValueError(
            f"2019 metadata rows ({len(reference_meta)}) "
            f"do not match train_2019 samples ({len(X)})."
        )

    reference_meta = reference_meta.reset_index(drop=True)

    reference_meta["month"] = (
        reference_meta[date_column]
        .dt.to_period("M")
        .astype(str)
    )

    print("\n2019 monthly sample counts:")
    print(
        reference_meta["month"]
        .value_counts()
        .sort_index()
    )

    # --------------------------------------------------------
    # Feature drift
    # --------------------------------------------------------

    print("\nCalculating BODMAS reference feature drift...")

    feature_drift_results = []

    months = sorted(
        reference_meta["month"].unique()
    )

    for month in months:

        print(f"Processing feature drift: {month}")

        mask = (
            reference_meta["month"].values == month
        )

        X_month = X[mask]

        ks_values = []
        significant = 0

        start = time.time()

        for feature_idx in range(X.shape[1]):

            try:

                stat, p_value = ks_2samp(
                    X[:, feature_idx],
                    X_month[:, feature_idx]
                )

                ks_values.append(stat)

                if p_value < 0.05:
                    significant += 1

            except Exception:
                ks_values.append(np.nan)

        ks_values = np.asarray(ks_values)

        valid = np.isfinite(ks_values)

        mean_ks = np.nanmean(ks_values)
        median_ks = np.nanmedian(ks_values)

        significant_pct = (
            significant / np.sum(valid)
        ) * 100

        print(
            f"Mean KS={mean_ks:.6f} | "
            f"Median KS={median_ks:.6f} | "
            f"Significant={significant_pct:.2f}% | "
            f"Time={time.time()-start:.2f}s"
        )

        feature_drift_results.append({
            "month": month,
            "mean_ks": mean_ks,
            "median_ks": median_ks,
            "significant_features_pct":
                significant_pct
        })

    feature_drift_df = pd.DataFrame(
        feature_drift_results
    )

    # --------------------------------------------------------
    # Models
    # --------------------------------------------------------

    models = {
        "random_forest":
            "results/bodmas_random_forest.pkl",

        "logistic_regression":
            "results/bodmas_logistic_regression.pkl",

        "xgboost":
            "results/bodmas_xgboost.pkl",

        "lightgbm":
            "results/bodmas_lightgbm.pkl"
    }

    all_results = []

    for model_name, model_path in models.items():

        print(
            f"\nLoading BODMAS {model_name}: "
            f"{model_path}"
        )

        model = joblib.load(model_path)

        ref_prob = model.predict_proba(X)[:, 1]
        ref_pred = (
            ref_prob >= 0.5
        ).astype(int)

        reference_pred_malware_pct = (
            np.mean(ref_pred) * 100
        )

        model_df = calculate_model_monthly_signals(
            model_name,
            model,
            X,
            y,
            reference_meta,
            reference_pred_malware_pct,
            feature_drift_df
        )

        output = os.path.join(
            RESULTS_DIR,
            f"bodmas_{model_name}_reference_monthly_monitoring.csv"
        )

        model_df.to_csv(
            output,
            index=False
        )

        all_results.append(model_df)

        print(f"Saved: {output}")

    all_df = pd.concat(
        all_results,
        ignore_index=True
    )

    output = os.path.join(
        RESULTS_DIR,
        "bodmas_reference_monthly_monitoring.csv"
    )

    all_df.to_csv(
        output,
        index=False
    )

    print("\nBODMAS reference monitoring saved:")
    print(output)


# ============================================================
# EMBER
# ============================================================

def process_ember():

    print("\n\n" + "#" * 80)
    print("EMBER — GENERATING JAN-JUN 2018 REFERENCE SIGNALS")
    print("#" * 80)

    data_dir = "data/EMBER/working"

    X_reference = np.load(
        os.path.join(
            data_dir,
            "X_reference.npy"
        )
    )

    y_reference = np.load(
        os.path.join(
            data_dir,
            "y_reference.npy"
        )
    )

    metadata = pd.read_csv(
        os.path.join(
            data_dir,
            "metadata.csv"
        )
    )

    print(
        "X_reference:",
        X_reference.shape
    )

    print(
        "y_reference:",
        y_reference.shape
    )

    print(
        "Metadata:",
        metadata.shape
    )

    # --------------------------------------------------------
    # Reference metadata
    # --------------------------------------------------------

    reference_meta = metadata[
        metadata["period"] == "reference"
    ].copy()

    if len(reference_meta) != len(
        X_reference
    ):
        raise ValueError(
            f"Reference metadata rows "
            f"({len(reference_meta)}) do not match "
            f"X_reference ({len(X_reference)})."
        )

    reference_meta = reference_meta.reset_index(
        drop=True
    )

    reference_meta["month"] = (
        reference_meta["appeared"]
        .astype(str)
    )

    print("\nEMBER reference months:")
    print(
        reference_meta["month"]
        .value_counts()
        .sort_index()
    )

    # --------------------------------------------------------
    # Feature drift
    # --------------------------------------------------------

    print("\nCalculating EMBER reference feature drift...")

    feature_drift_results = []

    months = sorted(
        reference_meta["month"].unique()
    )

    for month in months:

        print(f"Processing feature drift: {month}")

        mask = (
            reference_meta["month"].values == month
        )

        X_month = X_reference[mask]

        ks_values = []
        significant = 0

        start = time.time()

        for feature_idx in range(
            X_reference.shape[1]
        ):

            try:

                stat, p_value = ks_2samp(
                    X_reference[:, feature_idx],
                    X_month[:, feature_idx]
                )

                ks_values.append(stat)

                if p_value < 0.05:
                    significant += 1

            except Exception:
                ks_values.append(np.nan)

        ks_values = np.asarray(ks_values)

        valid = np.isfinite(ks_values)

        mean_ks = np.nanmean(ks_values)
        median_ks = np.nanmedian(ks_values)

        significant_pct = (
            significant / np.sum(valid)
        ) * 100

        print(
            f"Mean KS={mean_ks:.6f} | "
            f"Median KS={median_ks:.6f} | "
            f"Significant={significant_pct:.2f}% | "
            f"Time={time.time()-start:.2f}s"
        )

        feature_drift_results.append({
            "month": month,
            "mean_ks": mean_ks,
            "median_ks": median_ks,
            "significant_features_pct":
                significant_pct
        })

    feature_drift_df = pd.DataFrame(
        feature_drift_results
    )

    # --------------------------------------------------------
    # Models
    # --------------------------------------------------------

    models = {
        "random_forest":
            "results/ember_random_forest.pkl",

        "logistic_regression":
            "results/ember_logistic_regression.pkl",

        "xgboost":
            "results/ember_xgboost.pkl",

        "lightgbm":
            "results/ember_lightgbm.pkl"
    }

    all_results = []

    for model_name, model_path in models.items():

        print(
            f"\nLoading EMBER {model_name}: "
            f"{model_path}"
        )

        model = joblib.load(model_path)

        ref_prob = model.predict_proba(
            X_reference
        )[:, 1]

        ref_pred = (
            ref_prob >= 0.5
        ).astype(int)

        reference_pred_malware_pct = (
            np.mean(ref_pred) * 100
        )

        model_df = calculate_model_monthly_signals(
            model_name,
            model,
            X_reference,
            y_reference,
            reference_meta,
            reference_pred_malware_pct,
            feature_drift_df
        )

        output = os.path.join(
            RESULTS_DIR,
            f"ember_{model_name}_reference_monthly_monitoring.csv"
        )

        model_df.to_csv(
            output,
            index=False
        )

        all_results.append(model_df)

        print(f"Saved: {output}")

    all_df = pd.concat(
        all_results,
        ignore_index=True
    )

    output = os.path.join(
        RESULTS_DIR,
        "ember_reference_monthly_monitoring.csv"
    )

    all_df.to_csv(
        output,
        index=False
    )

    print("\nEMBER reference monitoring saved:")
    print(output)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 80)
    print("GENERATING MISSING REFERENCE-PERIOD MONITORING SIGNALS")
    print("=" * 80)

    process_bodmas()
    process_ember()

    print("\n" + "=" * 80)
    print("REFERENCE SIGNAL GENERATION COMPLETE")
    print("=" * 80)