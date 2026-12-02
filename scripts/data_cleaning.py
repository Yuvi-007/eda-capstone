import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Full state names, lowercase, mapped to the codes used in the dataset
STATE_CODES = {
    "maharashtra": "MH", "delhi": "DL", "karnataka": "KA", "tamil nadu": "TN",
    "gujarat": "GJ", "andhra pradesh": "AP", "uttar pradesh": "UP",
    "west bengal": "WB", "haryana": "HR", "punjab": "PN", "rajasthan": "RJ",
    "madhya pradesh": "MP",
}

# Payment mode spellings, lowercase, mapped to the standard label
PAYMENT_MODES = {
    "cod": "COD", "upi": "UPI", "card": "Card",
    "net banking": "Net Banking", "netbanking": "Net Banking", "wallet": "Wallet",
}

# Yes/No and 0/1 spellings, mapped to 1 or 0
YES_NO = {"yes": 1, "y": 1, "true": 1, "1": 1, "no": 0, "n": 0, "false": 0, "0": 0}

# Text columns that need trimming and spacing fixes
TEXT_COLUMNS = [
    "product_category", "sub_category", "payment_mode", "order_status",
    "buyer_state", "seller_state", "customer_segment", "device_type",
    "browser_type", "return_reason",
]


def tidy_text(series):
    # Remove spaces at the start and end, and squash double spaces into one
    return series.str.strip().str.replace(r"\s+", " ", regex=True)


def parse_dates(series):
    # Read each date format with its own pattern, so 05/03/2023 is always read as day-first
    text = series.astype("string").str.strip()

    # Drop a trailing time such as " 00:00:00" so the date patterns can match
    text = text.str.replace(r"\s+\d{2}:\d{2}:\d{2}$", "", regex=True)

    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    formats = {
        r"^\d{4}-\d{2}-\d{2}$": "%Y-%m-%d",
        r"^\d{2}/\d{2}/\d{4}$": "%d/%m/%Y",
        r"^\d{2}-\d{2}-\d{4}$": "%d-%m-%Y",
    }
    for pattern, fmt in formats.items():
        mask = text.str.match(pattern, na=False)
        parsed[mask] = pd.to_datetime(text[mask], format=fmt, errors="coerce")
    return parsed


def count_unparsed(raw, parsed):
    # Rows that had a date written but could not be read as one
    return int((raw.notna() & parsed.isna()).sum())


def clean(df):
    log = {"rows_in": len(df)}

    # Phase 1: remove rows we cannot use, and repeated rows
    df = df[df["transaction_id"].notna()].copy()
    log["removed_missing_transaction_id"] = log["rows_in"] - len(df)

    before = len(df)
    df = df.drop_duplicates(subset="transaction_id", keep="first")
    log["removed_duplicate_transaction_id"] = before - len(df)

    # A negative user_id is invalid, so blank it but keep the order
    bad_user = df["user_id"] < 0
    df.loc[bad_user, "user_id"] = np.nan
    log["user_id_negative_blanked"] = int(bad_user.sum())

    # Phase 2: standardise text, parse dates, convert yes/no flags to 0/1
    for col in TEXT_COLUMNS:
        df[col] = tidy_text(df[col].astype("string"))

    df["product_category"] = df["product_category"].str.title()
    df["sub_category"] = df["sub_category"].str.title()

    # Payment modes: lowercase first, then map to the standard label
    lowered_pay = df["payment_mode"].str.lower()
    df["payment_mode"] = lowered_pay.map(PAYMENT_MODES)
    log["payment_mode_unrecognised_set_missing"] = int(
        (lowered_pay.notna() & df["payment_mode"].isna()).sum()
    )

    # States: full names become codes, everything else is uppercased
    for col in ["buyer_state", "seller_state"]:
        lowered = df[col].str.lower()
        log[f"{col}_full_names_converted"] = int(lowered.isin(list(STATE_CODES)).sum())
        df[col] = lowered.map(STATE_CODES).fillna(df[col].str.upper())

    # Yes/No and 0/1 flags
    for col in ["return_flag", "has_reviews", "loyalty_member"]:
        raw = df[col]
        df[col] = raw.astype("string").str.strip().str.lower().map(YES_NO)
        log[f"{col}_unrecognised_set_missing"] = int((raw.notna() & df[col].isna()).sum())

    # Dates: parse each one, and log any that could not be read
    for col in ["transaction_date", "delivery_date", "return_date"]:
        raw = df[col]
        df[col] = parse_dates(raw)
        log[f"{col}_unparsed"] = count_unparsed(raw, df[col])

    # Keep only transactions inside the study period
    in_range = df["transaction_date"].between(pd.Timestamp("2022-01-01"), pd.Timestamp("2024-12-31"))
    log["removed_outside_date_range_or_no_date"] = int((~in_range).sum())
    df = df[in_range].copy()

    # Phase 3: logical fixes
    # A delivery cannot happen before the order was placed. Flag it and clear the delivery date.
    bad_delivery = df["delivery_date"] < df["transaction_date"]
    log["delivery_before_order_cleared"] = int(bad_delivery.sum())
    df["delivery_error"] = bad_delivery
    df.loc[bad_delivery, "delivery_date"] = pd.NaT

    # Recalculate delivery_days from the two dates, so it matches them exactly
    calc_days = (df["delivery_date"] - df["transaction_date"]).dt.days
    log["delivery_days_recalculated"] = int(
        (calc_days.notna() & df["delivery_days"].notna() & (calc_days != df["delivery_days"])).sum()
    )
    df["delivery_days"] = calc_days.where(calc_days.notna(), df["delivery_days"])
    
    # Rows where delivery came before the order have no valid delivery time
    df.loc[bad_delivery, "delivery_days"] = np.nan

    # A return reason or return date is only valid when the order was returned
    not_returned = df["return_flag"] == 0
    stray_reason = not_returned & df["return_reason"].notna()
    stray_return_date = not_returned & df["return_date"].notna()
    log["return_reason_cleared_without_return"] = int(stray_reason.sum())
    log["return_date_cleared_without_return"] = int(stray_return_date.sum())
    df.loc[stray_reason, "return_reason"] = np.nan
    df.loc[stray_return_date, "return_date"] = pd.NaT

    # A return cannot happen before the order was placed
    bad_return = df["return_date"] < df["transaction_date"]
    log["return_before_order_cleared"] = int(bad_return.sum())
    df.loc[bad_return, "return_date"] = pd.NaT

    # Discounts must be between 0 and 100
    bad_discount = (df["discount_percent"] < 0) | (df["discount_percent"] > 100)
    log["discount_out_of_range_blanked"] = int(bad_discount.sum())
    df.loc[bad_discount, "discount_percent"] = np.nan

    # Recalculate final_price where it differs from price x (1 - discount) by more than Rs 1
    expected = df["product_price"] * (1 - df["discount_percent"] / 100)
    wrong_final = df["final_price"].notna() & expected.notna() & ((df["final_price"] - expected).abs() > 1)
    log["final_price_recalculated"] = int(wrong_final.sum())
    df.loc[wrong_final, "final_price"] = expected[wrong_final]

    # Negative shipping costs are data entry errors, so blank them
    neg_ship = df["shipping_cost"] < 0
    log["shipping_cost_negative_blanked"] = int(neg_ship.sum())
    df.loc[neg_ship, "shipping_cost"] = np.nan

    # Negative GST is impossible, so blank it
    neg_gst = df["gst_amount"] < 0
    log["gst_negative_blanked"] = int(neg_gst.sum())
    df.loc[neg_gst, "gst_amount"] = np.nan

    # Phase 4: remove impossible rows, flag suspicious ones
    # Zero or negative prices and zero quantities cannot be real sales
    impossible = (df["product_price"] <= 0) | (df["final_price"] <= 0) | (df["quantity"] <= 0)
    log["removed_zero_or_negative_price_or_quantity"] = int(impossible.sum())
    df = df[~impossible].copy()

    # Flag unusual values for review, but keep them in the data
    df["flag_price_over_200k"] = df["product_price"] > 200_000
    df["flag_price_over_500k"] = df["product_price"] > 500_000
    df["flag_quantity_over_100"] = df["quantity"] > 100
    df["flag_session_over_600min"] = df["session_duration_min"] > 600
    df["flag_zero_gst"] = df["gst_amount"] == 0
    for flag in [c for c in df.columns if c.startswith("flag_")]:
        log[flag] = int(df[flag].sum())

    log["rows_out"] = len(df)
    return df, log


def main():
    parser = argparse.ArgumentParser(description="Clean the raw transactions file.")
    parser.add_argument("raw_csv", help="Path to the raw CSV")
    parser.add_argument("clean_csv", help="Where to save the cleaned CSV")
    parser.add_argument("log_json", help="Where to save the cleaning log")
    args = parser.parse_args()

    df = pd.read_csv(args.raw_csv, low_memory=False)
    cleaned, log = clean(df)

    Path(args.clean_csv).parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.clean_csv, index=False)

    Path(args.log_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log_json).write_text(json.dumps(log, indent=2, default=str))

    print(json.dumps(log, indent=2, default=str))


if __name__ == "__main__":
    main()