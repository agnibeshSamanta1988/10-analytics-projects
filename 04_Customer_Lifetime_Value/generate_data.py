"""Synthetic data generator. All data produced here is SYNTHETIC (simulated), seeded and reproducible.
Run from any directory:  python generate_data.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
START, END = pd.Timestamp("2022-01-01"), pd.Timestamp("2025-12-31")
STATES = pd.DataFrame(
    [("CA", "Los Angeles", "West", .17), ("TX", "Houston", "South", .13), ("FL", "Miami", "South", .09),
     ("NY", "New York", "Northeast", .10), ("PA", "Philadelphia", "Northeast", .06), ("IL", "Chicago", "Midwest", .07),
     ("OH", "Columbus", "Midwest", .05), ("GA", "Atlanta", "South", .05), ("NC", "Charlotte", "South", .05),
     ("MI", "Detroit", "Midwest", .05), ("WA", "Seattle", "West", .05), ("AZ", "Phoenix", "West", .04),
     ("MA", "Boston", "Northeast", .04), ("CO", "Denver", "West", .03), ("VA", "Richmond", "South", .02)],
    columns=["state", "city", "region", "weight"])


def ids(prefix, n, width=7, start=1):
    return np.array([f"{prefix}{i:0{width}d}" for i in range(start, start + n)], dtype=object)


def blank(rng, df, col, frac):
    """Inject missing values completely at random."""
    df.loc[rng.random(len(df)) < frac, col] = np.nan
    return df


def duplicate_rows(rng, df, frac):
    """Append exact duplicate records (simulates double-loading in a pipeline) and shuffle."""
    dup = df.sample(frac=frac, random_state=int(rng.integers(1e9)))
    return pd.concat([df, dup], ignore_index=True).sample(frac=1, random_state=int(rng.integers(1e9))).reset_index(drop=True)


def save(df, name):
    df.to_csv(OUT / name, index=False, date_format="%Y-%m-%d %H:%M:%S" if name.endswith("_ts.csv") else None)
    print(f"{name:32s} {len(df):>9,} rows  {df.shape[1]:>3} cols")


def write_dictionary(tables, meta):
    """tables: {file: DataFrame}; meta: {column or file.column: (definition, unit)}. Fails if a column is undocumented."""
    rows = []
    for fname, df in tables.items():
        for col in df.columns:
            key = f"{fname}.{col}" if f"{fname}.{col}" in meta else col
            if key not in meta:
                raise KeyError(f"No data dictionary entry for {fname}.{col}")
            definition, unit = meta[key]
            rows.append(dict(file=fname, column=col, datatype=str(df[col].dtype), definition=definition, unit=unit,
                             missing_pct=round(float(df[col].isna().mean()) * 100, 2), provenance="synthetic"))
    pd.DataFrame(rows).to_csv(OUT / "data_dictionary.csv", index=False)
    print(f"data_dictionary.csv              {len(rows):>9,} columns documented")


rng = np.random.default_rng(404)
N = 100_000
END_DAY = (END - START).days
CH = ["Paid Search", "Paid Social", "Organic", "Referral", "Affiliate", "Marketplace"]
mix = [.24, .26, .2, .1, .09, .11]
ch = rng.choice(6, N, p=mix)
# channel effects: purchase-rate multiplier, spend multiplier, early-dropout probability, base CAC
RATE = np.array([1.0, .85, 1.15, 1.35, .8, .75])
SPEND = np.array([1.05, .9, 1.0, 1.12, .88, .82])
DROP = np.array([.16, .22, .13, .09, .23, .27])
CAC = np.array([48.0, 42.0, 14.0, 22.0, 33.0, 26.0])
plan = rng.choice(["Standard", "Plus"], N, p=[.82, .18])
# first purchase date (acquisition)
acq = (rng.beta(1.1, 1.25, N) * (END_DAY - 14)).astype(int)
# BG/NBD-style behaviour: purchase rate ~ Gamma, dropout after each purchase ~ Beta
lam = rng.gamma(0.75, 1 / 62.0, N) * RATE[ch] * np.where(plan == "Plus", 1.3, 1)   # per day
a_b = 6.0
p_drop = rng.beta(1.6, 1.6 * (1 - DROP[ch]) / DROP[ch])
mean_value = rng.gamma(5.0, 1 / 5.0, N) * 58 * SPEND[ch] * np.where(plan == "Plus", 1.15, 1)

cust_idx, day = [np.arange(N)], [acq.copy()]
active = np.arange(N)
t = acq.astype(float).copy()
first_pass = True
while len(active):
    stay = (rng.random(len(active)) > p_drop[active]) | first_pass      # BG/NBD: no dropout before the first repeat
    first_pass = False
    active = active[stay]
    if not len(active):
        break
    t_new = t[active] + 1 + rng.exponential(1 / lam[active])
    keep = t_new <= END_DAY
    t[active] = t_new
    active = active[keep]
    cust_idx.append(active.copy()); day.append(t[active].astype(int))
ci = np.concatenate(cust_idx)
day = np.concatenate(day)
n = len(ci)
gross = rng.gamma(6.0, 1 / 6.0, n) * mean_value[ci] * (1 + .03 * day / 365)
date = START + pd.to_timedelta(day, "D")
promo = (rng.random(n) < .22 + .2 * date.month.isin([11, 12]))
disc_rate = np.where(promo, rng.choice([.1, .15, .2, .25], n, p=[.4, .3, .2, .1]), 0.0)
discount = gross * disc_rate
net = gross - discount
cogs = gross * rng.normal(.46, .05, n).clip(.3, .65)
fulfil = 4.2 + .03 * gross
tx = pd.DataFrame({"customer_id": ids("C", N)[ci], "transaction_date": date, "gross_amount": gross.round(2), "discount_amount": discount.round(2),
                   "net_revenue": net.round(2), "cost_of_goods": cogs.round(2), "fulfilment_cost": fulfil.round(2),
                   "returned_flag": (rng.random(n) < .055).astype(int),
                   "sales_channel": rng.choice(["Web", "App", "Store"], n, p=[.52, .31, .17]),
                   "product_category": rng.choice(["Apparel", "Footwear", "Accessories", "Home", "Beauty"], n, p=[.34, .2, .17, .15, .14])})
tx = tx.sort_values(["transaction_date", "customer_id"]).reset_index(drop=True)
tx.insert(0, "transaction_id", ids("T", len(tx), 8))

st = rng.choice(len(STATES), N, p=STATES.weight / STATES.weight.sum())
prof = pd.DataFrame({"customer_id": ids("C", N), "acquisition_date": START + pd.to_timedelta(acq, "D"), "acquisition_channel": np.array(CH)[ch],
                     "state": STATES.state.values[st], "region": STATES.region.values[st], "plan_type": plan,
                     "age": np.clip(rng.normal(37, 12, N), 18, 75).round(), "gender": rng.choice(["Female", "Male", "Undisclosed"], N, p=[.56, .4, .04]),
                     "device_preference": rng.choice(["Mobile", "Desktop", "Tablet"], N, p=[.66, .29, .05])})
prof["acquisition_month"] = prof.acquisition_date.dt.strftime("%Y-%m")

counts = prof.groupby(["acquisition_month", "acquisition_channel"]).size().rename("new_customers").reset_index()
idx = counts.acquisition_channel.map(dict(zip(CH, CAC)))
months_elapsed = (pd.to_datetime(counts.acquisition_month + "-01") - START).dt.days / 365
inflation = 1 + np.where(counts.acquisition_channel.isin(["Paid Social", "Paid Search"]), .11, .03) * months_elapsed
counts["cac_usd"] = (idx * inflation * rng.lognormal(0, .08, len(counts))).round(2)
counts["acquisition_spend_usd"] = (counts.cac_usd * counts.new_customers).round(2)
counts.insert(0, "cost_id", ids("AC", len(counts), 5))

neg = rng.choice(len(tx), 40, replace=False); tx.loc[neg, "net_revenue"] = -tx.loc[neg, "net_revenue"]    # sign errors from refund feed
blank(rng, tx, "sales_channel", .012); blank(rng, prof, "age", .05); blank(rng, prof, "gender", .02)
tx = duplicate_rows(rng, tx, .0025)

meta = {"transaction_id": ("Transaction key", "ID"), "customer_id": ("Customer key", "ID"), "transaction_date": ("Purchase date", "date"),
        "gross_amount": ("Order value before discount", "USD"), "discount_amount": ("Discount given", "USD"),
        "net_revenue": ("gross - discount (contains injected sign errors)", "USD"), "cost_of_goods": ("Product cost", "USD"),
        "fulfilment_cost": ("Pick, pack, ship", "USD"), "returned_flag": ("Order fully returned", "0/1"), "sales_channel": ("Channel", "category"),
        "product_category": ("Lead category", "category"), "acquisition_date": ("First purchase date", "date"),
        "acquisition_channel": ("Acquisition source", "category"), "state": ("US state", "code"), "region": ("US region", "category"),
        "plan_type": ("Membership plan", "category"), "age": ("Age", "years"), "gender": ("Gender", "category"),
        "device_preference": ("Main device", "category"), "acquisition_month": ("Cohort month", "YYYY-MM"), "cost_id": ("Cost record key", "ID"),
        "new_customers": ("Customers acquired", "count"), "cac_usd": ("Fully loaded acquisition cost per customer", "USD"),
        "acquisition_spend_usd": ("cac_usd x new_customers", "USD")}
save(tx, "customer_transactions.csv"); save(prof, "customer_profiles.csv"); save(counts, "acquisition_costs.csv")
write_dictionary({"customer_transactions.csv": tx, "customer_profiles.csv": prof, "acquisition_costs.csv": counts}, meta)

# ---- REAL data: UCI Online Retail II (converted once from the downloaded workbook, if present) ----
real_path = OUT / "real_uci_online_retail_II.csv"
xlsx = OUT.parents[1] / "_downloads" / "uci_online_retail_ii" / "x" / "online_retail_II.xlsx"
if not real_path.exists() and xlsx.exists():
    sheets = pd.read_excel(xlsx, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    real = pd.concat(sheets.values(), ignore_index=True)
    real.to_csv(real_path, index=False)
if real_path.exists():
    real = pd.read_csv(real_path, nrows=5000, dtype={"Invoice": str, "StockCode": str})
    d = pd.read_csv(OUT / "data_dictionary.csv")
    info = {"Invoice": ("Invoice number; prefix C = cancellation", "ID"), "StockCode": ("Product code", "ID"), "Description": ("Product name", "text"),
            "Quantity": ("Units (negative on cancellations)", "units"), "InvoiceDate": ("Invoice timestamp", "datetime"),
            "Price": ("Unit price", "GBP"), "Customer ID": ("Customer identifier", "ID"), "Country": ("Customer country", "text")}
    rows = [dict(file=real_path.name, column=c, datatype=str(real[c].dtype), definition=info[c][0], unit=info[c][1], missing_pct=np.nan,
                 provenance="REAL: UCI Online Retail II, Chen (2019), CC BY 4.0, doi:10.24432/C5CG6D") for c in real.columns]
    pd.concat([d, pd.DataFrame(rows)]).to_csv(OUT / "data_dictionary.csv", index=False)
    print("real UCI data ready")
else:
    print("NOTE: real UCI file not found; the notebook will skip its real-data section.")
