import os
import pandas as pd


# ============================================================
# FINAL WARNING EPISODE ANALYSIS
# ============================================================
#
# Frozen warning rule:
#     3 or more of 4 health signals abnormal
#
# New alert-handling rule:
#     Once a warning is issued, suppress repeated warnings
#     while the model remains in the same deterioration episode.
#
# A new warning is allowed only after the health signals recover
# and a new 3-of-4 abnormal condition occurs.
#
# IMPORTANT:
# - No Recall is used to generate warnings.
# - Recall is used ONLY to evaluate whether the warning
#   preceded an actual next-month degradation event.
# ============================================================


INPUT_FILE = "results/final_warning_improved_details.csv"

OUTPUT_DETAILS = "results/final_warning_episode_details.csv"
OUTPUT_SUMMARY = "results/final_warning_episode_summary.csv"


def evaluate(df, warning_column):
    d = df[df["has_next_month"]].copy()

    y_true = d["future_event"].astype(bool)
    y_pred = d[warning_column].astype(bool)

    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())
    fn = int((y_true & ~y_pred).sum())

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0 else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    far = (
        fp / (fp + tn)
        if fp + tn > 0 else 0
    )

    accuracy = (
        (tp + tn) / len(d)
        if len(d) > 0 else 0
    )

    return {
        "observations": len(d),
        "future_events": int(y_true.sum()),
        "warnings": int(y_pred.sum()),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "F1": f1,
        "false_alarm_rate": far,
    }


def main():

    print("=" * 70)
    print("FINAL WARNING EPISODE ANALYSIS")
    print("=" * 70)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Could not find {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    df["month"] = pd.to_datetime(df["month"])

    df = df.sort_values("month").reset_index(drop=True)

    # --------------------------------------------------------
    # Only evaluate final test period
    # --------------------------------------------------------

    test = df[
        df["period"] == "test"
    ].copy().reset_index(drop=True)

    # --------------------------------------------------------
    # The frozen 3-of-4 rule
    # --------------------------------------------------------

    test["strong_warning"] = (
        test["abnormal_signal_count"] >= 3
    )

    # --------------------------------------------------------
    # Episode-based warning logic
    #
    # A warning is issued when:
    #
    #   1. 3+ signals are abnormal
    #   2. AND we are not already inside an active
    #      warning episode.
    #
    # Recovery:
    #   A month with fewer than 3 abnormal signals ends
    #   the current warning episode.
    # --------------------------------------------------------

    episode_active = False

    episode_id = 0

    episode_warning = []

    episode_numbers = []

    for _, row in test.iterrows():

        strong_warning = bool(
            row["strong_warning"]
        )

        if strong_warning and not episode_active:

            # New deterioration episode
            episode_id += 1

            episode_active = True

            episode_warning.append(True)

        elif strong_warning and episode_active:

            # Same ongoing episode
            episode_warning.append(False)

        else:

            # Health signals recovered below 3/4
            episode_active = False

            episode_warning.append(False)

        episode_numbers.append(
            episode_id if episode_active else 0
        )

    test["episode_warning"] = episode_warning
    test["episode_id"] = episode_numbers

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    frozen_3of4 = evaluate(
        test,
        "strong_warning"
    )

    episode_based = evaluate(
        test,
        "episode_warning"
    )

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FROZEN 3-OF-4 WARNING")
    print("=" * 70)

    for key, value in frozen_3of4.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\n" + "=" * 70)
    print("EPISODE-BASED WARNING")
    print("=" * 70)

    for key, value in episode_based.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    # --------------------------------------------------------
    # Show warning months
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("EPISODE WARNINGS")
    print("=" * 70)

    warning_rows = test[
        test["episode_warning"]
    ][
        [
            "month",
            "abnormal_signal_count",
            "confidence_abnormal",
            "entropy_abnormal",
            "feature_drift_abnormal",
            "prediction_shift_abnormal",
            "recall",
            "next_recall",
            "future_event",
            "episode_id",
        ]
    ]

    if len(warning_rows) > 0:
        print(
            warning_rows.to_string(
                index=False
            )
        )
    else:
        print("No episode warnings generated.")

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = pd.DataFrame(
        [
            {
                "method": "frozen_3of4",
                **frozen_3of4,
            },
            {
                "method": "episode_based_3of4",
                **episode_based,
            },
        ]
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    df.loc[
        df["period"] == "test",
        "strong_warning"
    ] = test["strong_warning"].values

    df.loc[
        df["period"] == "test",
        "episode_warning"
    ] = test["episode_warning"].values

    df.loc[
        df["period"] == "test",
        "episode_id"
    ] = test["episode_id"].values

    df.to_csv(
        OUTPUT_DETAILS,
        index=False
    )

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False
    )

    print("\n" + "=" * 70)
    print("FILES CREATED")
    print("=" * 70)

    print(OUTPUT_DETAILS)
    print(OUTPUT_SUMMARY)

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
    