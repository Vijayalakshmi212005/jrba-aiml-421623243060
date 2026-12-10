
# AI-assisted (ChatGPT), checked by me.

import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_customers(raw):
    df = raw.copy()

    # R1: Remove leading and trailing spaces
    for col in df.columns:
        df[col] = df[col].str.strip()

    # R2: Convert plan and area_type to Title case
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Convert monthly_fee into whole numbers
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "", case=False, regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["monthly_fee"] = pd.to_numeric(df["monthly_fee"]).astype(int)

    # R4: Convert churned Yes/No into 1/0
    df["churned"] = df["churned"].str.lower().map(
        {"yes": 1, "no": 0}
    )
    df = df.dropna(subset=["churned"])
    df["churned"] = df["churned"].astype(int)

    # R5: Remove duplicate customer IDs
    df = df.drop_duplicates(subset=["customer_id"], keep="first")

    # R6: Keep tenure_months >= 1
    df["tenure_months"] = pd.to_numeric(
        df["tenure_months"], errors="coerce"
    )
    df = df[df["tenure_months"] >= 1].copy()
    df["tenure_months"] = df["tenure_months"].astype(int)

    # R7: Convert avg_speed_mbps into numeric values
    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"], errors="coerce"
    )

    # R8: Convert specified columns into integers
    int_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for col in int_columns:
        df[col] = pd.to_numeric(df[col]).astype(int)

    # Return original column order and reset index
    return df[raw.columns].reset_index(drop=True)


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

    missing_speed = clean["avg_speed_mbps"].isna().sum()
    churn_rate = clean["churned"].mean() * 100

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {churn_rate:.1f}%")
    print(f"Missing avg_speed_mbps: {missing_speed}")

    output_dir = Path("out")
    output_dir.mkdir(exist_ok=True)

    # Save cleaned customer data
    clean.to_csv(output_dir / "customers_clean.csv", index=False)

    # Create two EDA bar charts
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    churn_rate_by(clean, "payment_mode").plot(
        kind="bar", ax=axes[0], title="Churn Rate by Payment Mode"
    )
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_xlabel("Payment Mode")

    churn_rate_by(clean, "support_calls_last_3m").plot(
        kind="bar", ax=axes[1], title="Churn Rate by Support Calls"
    )
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_xlabel("Support Calls")

    plt.tight_layout()
    plt.savefig(output_dir / "eda.png")
    plt.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
