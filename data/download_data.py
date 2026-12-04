"""Download the two datasets used in the midterm and store local CSV copies in data/.

The notebooks fetch the same data directly (fetch_openml / fetch_california_housing) and
cache it in scikit-learn's data directory, so running this script is optional. It is
provided to keep a local copy of the raw data next to the code and for offline inspection.

Usage (from the repository root):
    python data/download_data.py

Outputs:
    data/telco_customer_churn.csv   Telco Customer Churn (OpenML, name="Telco-Customer-Churn", v1), 7,043 rows
    data/california_housing.csv     California Housing (sklearn), 20,640 rows
                                    (Q3 uses a 6,000-row sample drawn with random_state=42)
"""
from pathlib import Path

from sklearn.datasets import fetch_california_housing, fetch_openml

DATA_DIR = Path(__file__).resolve().parent


def main() -> None:
    telco = fetch_openml(name="Telco-Customer-Churn", version=1, as_frame=True).frame
    telco.to_csv(DATA_DIR / "telco_customer_churn.csv", index=False)
    print("telco_customer_churn.csv:", telco.shape)

    housing = fetch_california_housing(as_frame=True).frame
    housing.to_csv(DATA_DIR / "california_housing.csv", index=False)
    print("california_housing.csv:", housing.shape)


if __name__ == "__main__":
    main()
