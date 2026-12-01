"""How Detroit handles pothole reports today, from the city's 311 data (Improve Detroit)."""
import json
import sys
import numpy as np
import pandas as pd
from .config import DETROIT_CSV, RESULTS

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load(path=DETROIT_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False, parse_dates=["created_at", "closed_at"])
    return df[df["issue_type"].str.strip().str.lower() == "potholes"].copy()


def analyze(p: pd.DataFrame) -> dict:
    p["year"] = p["created_at"].dt.year
    p["month"] = p["created_at"].dt.month
    closed = p[p["is_closed"] == 1]
    full_years = p[p["year"].between(p["year"].min() + 1, p["year"].max() - 1)]

    by_year = p.groupby("year").size()
    med_by_year = closed.groupby("year")["days_to_close"].median()
    # seasonality: average share of a full year's reports that land in each month
    month_share = (full_years.groupby("month").size() / len(full_years) * 100).reindex(range(1, 13), fill_value=0)

    addr = p["address"].fillna("").str.strip().str.lower()
    counts = addr[addr != ""].value_counts()
    repeat_reports = int(counts[counts >= 2].sum())

    hood = p.groupby("neighborhood").agg(reports=("issue_id", "size"),
                                         median_days=("days_to_close", "median"))
    hood = hood.sort_values("reports", ascending=False).head(8)

    # hotspot grid (~1 km cells) for a dot map
    g = p.dropna(subset=["latitude", "longitude"])
    g = g[g["latitude"].between(42.25, 42.46) & g["longitude"].between(-83.29, -82.90)]
    cells = (g.assign(la=(g["latitude"] / 0.009).round() * 0.009,
                      lo=(g["longitude"] / 0.012).round() * 0.012)
              .groupby(["la", "lo"]).size().reset_index(name="n"))

    fast = closed["days_to_close"]
    return {
        "total_reports": int(len(p)),
        "first_date": str(p["created_at"].min().date()),
        "last_date": str(p["created_at"].max().date()),
        "pct_closed": round(len(closed) / len(p) * 100, 1),
        "median_days_to_close": round(float(fast.median()), 1),
        "mean_days_to_close": round(float(fast.mean()), 1),
        "pct_closed_within_7_days": round(float((fast <= 7).mean() * 100), 1),
        "pct_over_30_days": round(float((fast > 30).mean() * 100), 1),
        "median_hours_to_ack": round(float(p["hours_to_ack"].median()), 1),
        "repeat_address_reports": repeat_reports,
        "repeat_address_share": round(repeat_reports / len(p) * 100, 1),
        "peak_month": MONTHS[int(month_share.idxmax()) - 1],
        "peak_month_share": round(float(month_share.max()), 1),
        "spring_share": round(float(month_share.loc[[2, 3, 4]].sum()), 1),
        "by_year": {int(k): int(v) for k, v in by_year.items()},
        "median_days_by_year": {int(k): round(float(v), 1) for k, v in med_by_year.items()},
        "month_share": {MONTHS[k - 1]: round(float(v), 2) for k, v in month_share.items()},
        "top_neighborhoods": [{"name": n, "reports": int(r.reports), "median_days": round(float(r.median_days), 1)}
                              for n, r in hood.iterrows()],
        "sources": {str(k): int(v) for k, v in p["report_source"].fillna("unknown").value_counts().items()},
        "grid": cells.sort_values("n", ascending=False).head(400).round(4).values.tolist(),
    }


def main():
    if not DETROIT_CSV.exists():
        print(f"Detroit data not found at {DETROIT_CSV} - skipping the 311 analysis.")
        print("Run the detroit-311-dashboard project first to create it.")
        return None
    out = analyze(load())
    (RESULTS / "detroit_potholes.json").write_text(json.dumps(out, indent=2))
    print(f"311: {out['total_reports']:,} pothole reports, median {out['median_days_to_close']} days to close, "
          f"peak month {out['peak_month']} ({out['peak_month_share']}%)")
    return out


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 0)
