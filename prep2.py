
import sys
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_raw(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


def clean_customers(raw):
    df = raw.copy(deep=True)

    # R1: Remove leading and trailing spaces
    for column in df.columns:
        df[column] = df[column].str.strip()

    # R2: Convert plan and area_type to Title Case
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Convert monthly_fee into whole numbers
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace(r"(?i)rs", "", regex=True)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["monthly_fee"] = pd.to_numeric(
        df["monthly_fee"], errors="raise"
    ).astype(int)

    # R4: Convert churned Yes/No into 1/0
    df["churned"] = df["churned"].str.lower()
    df = df[df["churned"].isin(["yes", "no"])].copy()
    df["churned"] = df["churned"].map(
        {"yes": 1, "no": 0}
    )

    # R5: Remove duplicate customer IDs
    df = df.drop_duplicates(
        subset="customer_id", keep="first"
    )

    # R6: Keep tenure_months >= 1
    df["tenure_months"] = pd.to_numeric(
        df["tenure_months"], errors="coerce"
    )
    df = df[
        df["tenure_months"].notna()
        & (df["tenure_months"] >= 1)
        & (df["tenure_months"] % 1 == 0)
    ].copy()
    df["tenure_months"] = df["tenure_months"].astype(int)

    # R7: Convert average speed into numbers
    # Missing values remain NaN
    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"], errors="coerce"
    )

    # R8: Convert the three columns into integers
    int_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for column in int_columns:
        df[column] = pd.to_numeric(
            df[column], errors="raise"
        ).astype(int)

    # Return original column order and reset index
    return df[raw.columns.tolist()].reset_index(drop=True)


def churn_rate_by(df, column):
    return (
        df.groupby(column)["churned"]
        .mean()
        .mul(100)
        .round(1)
        .sort_index()
    )


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    path = argv[0] if argv else "data/customers.csv"

    raw = load_raw(path)
    clean = clean_customers(raw)

    output_dir = Path("out")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save cleaned data
    clean.to_csv(
        output_dir / "customers_clean.csv",
        index=False
    )

    # Calculate EDA values
    churn_rate = clean["churned"].mean() * 100
    missing_speed = clean["avg_speed_mbps"].isna().sum()

    # Create two bar charts side by side
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    payment_churn = churn_rate_by(clean, "payment_mode")
    payment_churn.plot(
        kind="bar", ax=axes[0], title="Churn by Payment Mode"
    )
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_xlabel("Payment Mode")
    axes[0].tick_params(axis="x", rotation=0)

    calls_churn = churn_rate_by(
        clean, "support_calls_last_3m"
    )
    calls_churn.plot(
        kind="bar", ax=axes[1],
        title="Churn by Support Calls"
    )
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_xlabel("Support Calls (Last 3 Months)")
    axes[1].tick_params(axis="x", rotation=0)

    fig.tight_layout()
    fig.savefig(output_dir / "eda.png", dpi=150)
    plt.close(fig)

    # Print exactly four lines
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {churn_rate:.1f}%")
    print(f"Missing avg_speed_mbps: {missing_speed}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
