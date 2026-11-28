"""Data cleaning and client-level feature construction."""
import numpy as np
import pandas as pd

from src import config


def parse_dob(value: str) -> pd.Timestamp:
    """Parse the two date formats found in the raw file.

    Dash-separated values follow day-month-year, slash-separated values
    follow month/day/year.
    """
    if "-" in value:
        return pd.to_datetime(value, format="%d-%m-%Y")
    return pd.to_datetime(value, format="%m/%d/%Y")


def clean_clients(clients: pd.DataFrame) -> pd.DataFrame:
    """Clean the clients table: duplicates, labels, missing values, age."""
    df = clients.copy()

    # Normalise text columns
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip()

    # Remove duplicated clients
    df = df.drop_duplicates(subset="client_id").drop_duplicates(
        subset=[c for c in df.columns if c != "client_id"]
    )

    # Harmonise categorical labels with the project vocabulary
    df["client_type"] = df["client_type"].replace({"Company": "Corporate"})
    df["acquisition_purpose"] = df["acquisition_purpose"].replace(
        {"Home": "Personal use"}
    )
    df["gender"] = df["gender"].replace({"M": "Male", "F": "Female"})

    # Age from date of birth
    df["dob"] = df["date_of_birth"].apply(parse_dob)
    df["age"] = (pd.Timestamp(config.AGE_REFERENCE_DATE) - df["dob"]).dt.days // 365

    # Handle missing values: mode for categories, median for numbers
    for col in ["client_type", "gender", "country", "region",
                "acquisition_purpose", "loan_applied", "referral_channel"]:
        df[col] = df[col].replace({"nan": np.nan, "": np.nan})
        df[col] = df[col].fillna(df[col].mode().iloc[0])
    for col in ["age", "satisfaction_score"]:
        df[col] = df[col].fillna(df[col].median())

    return df.drop(columns=["dob"])


def clean_properties(properties: pd.DataFrame) -> pd.DataFrame:
    """Clean the properties table: price strings, dates, duplicates."""
    df = properties.copy().drop_duplicates(subset="listing_id")
    df["sale_price"] = (
        df["sale_price"].astype(str).str.replace(r"[\$,]", "", regex=True).astype(float)
    )
    df["transaction_date"] = pd.to_datetime(df["transaction_date"], format="%m-%d-%Y")
    return df


def build_client_table(clients: pd.DataFrame, properties: pd.DataFrame) -> pd.DataFrame:
    """Join cleaned clients with aggregated purchase behaviour."""
    sold = properties[properties["listing_status"] == "Sold"]
    purchases = sold.groupby("client_ref").agg(
        n_units=("listing_id", "count"),
        total_spend=("sale_price", "sum"),
        avg_price=("sale_price", "mean"),
        avg_area_sqft=("floor_area_sqft", "mean"),
        office_share=("unit_category", lambda s: (s == "Office").mean()),
        first_purchase=("transaction_date", "min"),
        last_purchase=("transaction_date", "max"),
    )
    df = clients.merge(purchases, left_on="client_id", right_index=True, how="left")

    # Clients without any sale are kept with zero purchase activity
    for col in ["n_units", "total_spend", "avg_price", "avg_area_sqft", "office_share"]:
        df[col] = df[col].fillna(0)

    # Group rare countries and keep the major markets visible
    top = df["country"].value_counts().index[: config.TOP_COUNTRIES]
    df["country_group"] = np.where(df["country"].isin(top), df["country"], "Other")
    df["is_international"] = np.where(df["country"] == "USA", "Domestic", "International")

    # Label encoding of region (frequency rank), kept for reference only
    region_rank = df["region"].value_counts().rank(method="first").astype(int)
    df["region_code"] = df["region"].map(region_rank)

    return df.reset_index(drop=True)


def load_client_table() -> pd.DataFrame:
    """Read raw files and return the final client-level table."""
    clients = clean_clients(pd.read_csv(config.CLIENTS_FILE))
    properties = clean_properties(pd.read_csv(config.PROPERTIES_FILE))
    return build_client_table(clients, properties)
