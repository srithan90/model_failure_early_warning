import pandas as pd
from pathlib import Path


# ============================================================
# SETTINGS
# ============================================================

INPUT_FILE = "results/development_signals.csv"

OUTPUT_FILE = "results/development_rule_comparison.csv"


# ============================================================
# 2016 REFERENCE VALUES
# ============================================================

REFERENCE_CONFIDENCE = 0.9287

REFERENCE_ENTROPY = 0.2491


# ============================================================
# TEST DIFFERENT THRESHOLDS
# ============================================================

CONFIDENCE_MULTIPLIERS = [
    0.90,
    0.88,
    0.85
]

ENTROPY_MULTIPLIERS = [
    1.50,
    1.75,
    2.00
]

KS_THRESHOLDS = [
    0.015,
    0.020,
    0.025
]


# ============================================================
# DEGRADATION DEFINITION
# ============================================================

REFERENCE_RECALL = 0.9259

DEGRADATION_THRESHOLD = (
    REFERENCE_RECALL - 0.10
)

MINIMUM_POSITIVE_SAMPLES = 30


# ============================================================
# LOAD DATA
# ============================================================

print("Loading development signals...")

df = pd.read_csv(
    INPUT_FILE
)

print(
    f"Loaded {len(df)} monthly observations."
)


# ============================================================
# CREATE DEGRADATION LABEL
# ============================================================

df["actual_degradation"] = (

    (df["positive_samples"]
     >= MINIMUM_POSITIVE_SAMPLES)

    &

    (df["recall"]
     < DEGRADATION_THRESHOLD)
)


# ============================================================
# REMOVE TINY / INVALID MONTHS
# ============================================================

evaluation_df = df[
    df["positive_samples"]
    >= MINIMUM_POSITIVE_SAMPLES
].copy()


print(
    f"Eligible months for comparison: "
    f"{len(evaluation_df)}"
)

print(
    f"Actual degradation months: "
    f"{evaluation_df['actual_degradation'].sum()}"
)


# ============================================================
# STORE COMPARISON RESULTS
# ============================================================

comparison_results = []


# ============================================================
# TEST RULE COMBINATIONS
# ============================================================

for confidence_multiplier in (
    CONFIDENCE_MULTIPLIERS
):

    confidence_threshold = (
        REFERENCE_CONFIDENCE
        *
        confidence_multiplier
    )


    for entropy_multiplier in (
        ENTROPY_MULTIPLIERS
    ):

        entropy_threshold = (
            REFERENCE_ENTROPY
            *
            entropy_multiplier
        )


        for ks_threshold in (
            KS_THRESHOLDS
        ):


            # ------------------------------------------------
            # SIGNALS
            # ------------------------------------------------

            low_confidence = (
                evaluation_df[
                    "mean_confidence"
                ]
                <
                confidence_threshold
            )


            high_entropy = (
                evaluation_df[
                    "mean_entropy"
                ]
                >
                entropy_threshold
            )


            feature_drift = (
                evaluation_df[
                    "mean_ks"
                ]
                >=
                ks_threshold
            )


            # ------------------------------------------------
            # NUMBER OF SIGNALS
            # ------------------------------------------------

            signal_count = (

                low_confidence.astype(int)

                +

                high_entropy.astype(int)

                +

                feature_drift.astype(int)

            )


            # ------------------------------------------------
            # WARNING RULE
            # ------------------------------------------------

            warning = (
                signal_count >= 2
            )


            # ------------------------------------------------
            # PERFORMANCE
            # ------------------------------------------------

            degradation = (
                evaluation_df[
                    "actual_degradation"
                ]
                .values
            )


            warning_values = (
                warning.values
            )


            # ------------------------------------------------
            # TRUE POSITIVES
            # ------------------------------------------------

            true_positive = (

                warning_values
                &
                degradation

            ).sum()


            # ------------------------------------------------
            # FALSE POSITIVES
            # ------------------------------------------------

            false_positive = (

                warning_values
                &
                ~degradation

            ).sum()


            # ------------------------------------------------
            # MISSED DEGRADATION
            # ------------------------------------------------

            false_negative = (

                ~warning_values
                &
                degradation

            ).sum()


            # ------------------------------------------------
            # TRUE NEGATIVE
            # ------------------------------------------------

            true_negative = (

                ~warning_values
                &
                ~degradation

            ).sum()


            # ------------------------------------------------
            # DETECTION RATE
            # ------------------------------------------------

            if (
                true_positive
                +
                false_negative
            ) > 0:

                detection_rate = (

                    true_positive
                    /
                    (
                        true_positive
                        +
                        false_negative
                    )
                    *
                    100

                )

            else:

                detection_rate = 0


            # ------------------------------------------------
            # FALSE WARNING RATE
            # ------------------------------------------------

            if (
                false_positive
                +
                true_negative
            ) > 0:

                false_warning_rate = (

                    false_positive
                    /
                    (
                        false_positive
                        +
                        true_negative
                    )
                    *
                    100

                )

            else:

                false_warning_rate = 0


            # ------------------------------------------------
            # PRECISION
            # ------------------------------------------------

            if (
                true_positive
                +
                false_positive
            ) > 0:

                warning_precision = (

                    true_positive
                    /
                    (
                        true_positive
                        +
                        false_positive
                    )
                    *
                    100

                )

            else:

                warning_precision = 0


            # ------------------------------------------------
            # STORE
            # ------------------------------------------------

            comparison_results.append({

                "confidence_multiplier":
                    confidence_multiplier,

                "confidence_threshold":
                    confidence_threshold,

                "entropy_multiplier":
                    entropy_multiplier,

                "entropy_threshold":
                    entropy_threshold,

                "ks_threshold":
                    ks_threshold,

                "true_positive":
                    true_positive,

                "false_positive":
                    false_positive,

                "false_negative":
                    false_negative,

                "true_negative":
                    true_negative,

                "detection_rate":
                    detection_rate,

                "false_warning_rate":
                    false_warning_rate,

                "warning_precision":
                    warning_precision

            })


# ============================================================
# CREATE RESULTS DATAFRAME
# ============================================================

comparison = pd.DataFrame(
    comparison_results
)


# ============================================================
# SORT RESULTS
# ============================================================

comparison = comparison.sort_values(

    [
        "false_warning_rate",
        "detection_rate"
    ],

    ascending=[
        True,
        False
    ]

).reset_index(drop=True)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("DEVELOPMENT RULE COMPARISON")
print("=" * 70)

print(
    comparison.to_string(
        index=False
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

Path("results").mkdir(
    exist_ok=True
)

comparison.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SHOW BEST BALANCED CANDIDATES
# ============================================================

print("\n")
print("=" * 70)
print("TOP CANDIDATE RULES")
print("=" * 70)

print(
    comparison[
        [
            "confidence_multiplier",
            "entropy_multiplier",
            "ks_threshold",
            "detection_rate",
            "false_warning_rate",
            "warning_precision"
        ]
    ]
    .head(10)
    .to_string(
        index=False
    )
)


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n")
print("=" * 70)
print("COMPARISON COMPLETE")
print("=" * 70)

print(
    f"Saved to: {OUTPUT_FILE}"
)