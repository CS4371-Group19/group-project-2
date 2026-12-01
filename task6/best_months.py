"""Rank Chicago's visit months by temperature comfort and reported incidents."""

import argparse
from calendar import month_name
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MONTHS = set(range(1, 13))
INCIDENT_YEARS = {2022, 2023, 2024}


def relative_penalty(values: pd.Series) -> pd.Series:
    """Scale the lowest value to 0 and the highest to 1."""
    spread = values.max() - values.min()
    return (values - values.min()) / spread if spread else values * 0


def best_months(temperature_csv: Path, incident_parquet: Path) -> pd.DataFrame:
    temps = pd.read_csv(temperature_csv)
    chicago = temps.loc[
        (temps["City"] == "Chicago")
        & (temps["State"] == "Illinois")
        & temps["Year"].between(2020, 2024)
        & temps["AvgTemperature"].notna()
        & temps["AvgTemperature"].ne(-99)
    ]
    mean_temp = chicago.groupby("Month")["AvgTemperature"].mean()
    if set(mean_temp.index) != MONTHS:
        raise ValueError("Expected temperature data for all twelve Chicago months.")

    incidents = pd.read_parquet(
        incident_parquet, columns=["year", "month", "total_incidents"]
    )
    incidents = incidents.loc[incidents["year"].isin(INCIDENT_YEARS)]
    city_totals = incidents.groupby(["year", "month"])["total_incidents"].sum()
    if set(city_totals.index) != {(y, m) for y in INCIDENT_YEARS for m in MONTHS}:
        raise ValueError("Expected incident totals for every month from 2022 to 2024.")

    result = pd.DataFrame({"avg_temperature_f": mean_temp})
    result.index.name = "month"
    result["distance_from_70_f"] = (result["avg_temperature_f"] - 70).abs()
    result["avg_reported_incidents"] = city_totals.groupby("month").mean()
    # Temperature comfort gets 70% weight and reported incident volume gets 30%.
    result["score"] = 100 * (
        1 - 0.7 * relative_penalty(result["distance_from_70_f"])
        - 0.3 * relative_penalty(result["avg_reported_incidents"])
    )
    result = result.reset_index().sort_values(["score", "month"], ascending=[False, True])
    result.insert(0, "rank", range(1, len(result) + 1))
    result.insert(2, "month_name", result["month"].map(lambda month: month_name[month]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temperatures", type=Path, required=True)
    parser.add_argument(
        "--incidents", type=Path, default=ROOT / "task1/data/neighbourhood_month.parquet"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "task6/output/t6_best_months.csv"
    )
    args = parser.parse_args()
    results = best_months(args.temperatures, args.incidents)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False, float_format="%.2f")
    print(results.head(3).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
