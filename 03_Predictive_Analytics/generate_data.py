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


rng = np.random.default_rng(303)
days = pd.date_range(START, END)
D, NS, NP = len(days), 10, 40
t_ = np.arange(D)
CAT = {"Beverages": (3.5, 55, .18, 190), "Snacks": (3.0, 48, .05, 0), "Frozen": (5.5, 26, .22, 200),
       "Household": (7.5, 20, .03, 0), "Personal Care": (9.0, 15, .06, 150), "Seasonal Goods": (14.0, 10, .65, 355)}
cat = rng.choice(list(CAT), NP)
cat[:6] = list(CAT)
base_price = np.array([CAT[c][0] for c in cat]) * rng.lognormal(0, .2, NP)
pf = pd.DataFrame({"product_id": ids("SKU", NP, 3), "category": cat,
                   "brand_tier": rng.choice(["Value", "Core", "Premium"], NP, p=[.25, .55, .2]),
                   "base_price": base_price.round(2), "unit_cost": (base_price * rng.uniform(.5, .7, NP)).round(2),
                   "pack_size": rng.choice([1, 4, 6, 12], NP), "shelf_life_days": rng.choice([30, 90, 180, 365], NP),
                   "supplier_lead_time_days": rng.integers(3, 22, NP), "launch_year": rng.integers(2015, 2022, NP)})
stores = ids("ST", NS, 2)
st_reg = np.array(["West", "West", "South", "South", "South", "Northeast", "Northeast", "Midwest", "Midwest", "West"])
st_fmt = np.array(["Hypermarket", "Supermarket", "Supermarket", "Convenience", "Hypermarket", "Supermarket", "Convenience", "Supermarket", "Hypermarket", "Convenience"])
fmt_mult = {"Hypermarket": 1.7, "Supermarket": 1.0, "Convenience": .5}
holidays = days.strftime("%m-%d").isin(["01-01", "05-27", "07-04", "09-02", "11-26", "11-27", "11-28", "12-22", "12-23", "12-24", "12-31"])
doy = days.day_of_year.values
dow = days.day_of_week.values
temp_base = {"West": (19, 7), "South": (22, 8), "Northeast": (11, 12), "Midwest": (10, 13)}
temps = {r: m + a * np.sin(2 * np.pi * (doy - 110) / 365) + rng.normal(0, 2.5, D) for r, (m, a) in temp_base.items()}
elasticity = rng.uniform(-2.6, -.9, NP)
rows = []
for s in range(NS):
    store_trend = 1 + rng.normal(.035, .025) * t_ / 365
    for p in range(NP):
        _, vol, amp, peak = CAT[cat[p]]
        mu = vol * fmt_mult[st_fmt[s]] * rng.lognormal(0, .2) * store_trend
        mu = mu * np.exp(amp * np.cos(2 * np.pi * (doy - peak) / 365))
        mu *= np.array([.86, .85, .9, .95, 1.1, 1.28, 1.12])[dow]
        mu *= np.where(holidays, 1.35, 1.0)
        # promotions are planned in weekly blocks, more often around holidays
        wk = t_ // 7
        promo_wk = rng.random(wk.max() + 1) < .12
        promo = promo_wk[wk]
        depth = np.where(promo, rng.choice([.10, .20, .30], wk.max() + 1, p=[.45, .4, .15])[wk], 0)
        price = pf.base_price[p] * (1 + .04 * (days.year.values - 2022)) * (1 - depth)
        mu *= (1 - depth) ** elasticity[p] * np.where(promo, 1.10, 1)
        mu *= np.where(cat[p] == "Beverages", 1 + .012 * (temps[st_reg[s]] - 15), 1)
        ar = np.zeros(D)
        e = rng.normal(0, .09, D)
        for i in range(1, D):
            ar[i] = .7 * ar[i - 1] + e[i]
        demand = rng.poisson(np.clip(mu * np.exp(ar), .05, None))
        stockout = rng.random(D) < .012 + .03 * promo
        units = np.where(stockout, (demand * rng.uniform(0, .5, D)).astype(int), demand)
        rows.append(pd.DataFrame({"date": days, "store_id": stores[s], "product_id": pf.product_id[p], "region": st_reg[s],
                                  "store_format": st_fmt[s], "units_sold": units, "unit_price": price.round(2),
                                  "discount_pct": depth, "promo_flag": promo.astype(int), "holiday_flag": holidays.astype(int),
                                  "avg_temp_c": temps[st_reg[s]].round(1), "stockout_flag": stockout.astype(int)}))
hs = pd.concat(rows, ignore_index=True)
hs["revenue"] = (hs.units_sold * hs.unit_price).round(2)
hs.insert(0, "record_id", ids("R", len(hs), 7))
spikes = rng.choice(len(hs), 250, replace=False)
hs.loc[spikes, "units_sold"] = hs.loc[spikes, "units_sold"] * rng.integers(6, 12, len(spikes))  # bulk institutional orders
hs.loc[spikes, "revenue"] = (hs.loc[spikes, "units_sold"] * hs.loc[spikes, "unit_price"]).round(2)
blank(rng, hs, "avg_temp_c", .03); blank(rng, hs, "unit_price", .004)
hs = duplicate_rows(rng, hs, .002)

# customer features: snapshot at 2025-06-30, outcome = purchase in the following 90 days
N = 120_000
latent = rng.gamma(1.1, 1.0, N)                       # unobserved purchase intensity (per month)
alive = rng.random(N) < .78
tenure = rng.integers(2, 48, N)
active = np.where(alive, latent, latent * .06)
p12 = rng.poisson(latent * np.minimum(tenure, 12) * np.where(alive, 1, .45))
p3 = rng.poisson(active * np.minimum(tenure, 3))
p12 = np.maximum(p12, p3)
recency = np.where(p3 > 0, rng.exponential(30 / np.maximum(p3 / 3, .2)).clip(0, 89), 90 + rng.exponential(np.where(alive, 60, 200))).astype(int)
aov = rng.lognormal(3.5, .45, N)
visits = rng.poisson(2 + 3 * active)
email_open = np.clip(rng.beta(2, 5, N) + .06 * alive + rng.normal(0, .03, N), 0, 1)
future = rng.poisson(active * 3 * rng.gamma(8, 1 / 8, N))
cf = pd.DataFrame({"customer_id": ids("CU", N), "snapshot_date": "2025-06-30", "region": rng.choice(["West", "South", "Northeast", "Midwest"], N),
                   "age_band": rng.choice(["18-24", "25-34", "35-44", "45-54", "55+"], N, p=[.1, .27, .26, .2, .17]),
                   "loyalty_tier": np.select([p12 >= 24, p12 >= 10, p12 >= 3], ["Gold", "Silver", "Bronze"], "Non-member"),
                   "tenure_months": tenure, "orders_last_12m": p12, "orders_last_3m": p3, "days_since_last_order": recency,
                   "avg_order_value": aov.round(2), "web_visits_last_30d": visits, "email_open_rate": email_open.round(3),
                   "preferred_category": rng.choice(list(CAT), N), "purchased_next_90d": (future > 0).astype(int)})
blank(rng, cf, "email_open_rate", .09); blank(rng, cf, "age_band", .05)

meta = {"record_id": ("Daily store-SKU record key", "ID"), "date": ("Sales date", "date"), "store_id": ("Store key", "ID"),
        "product_id": ("SKU key", "ID"), "region": ("Region", "category"), "store_format": ("Store format", "category"),
        "units_sold": ("Units sold (censored on stock-out days; rare bulk orders)", "units"), "unit_price": ("Shelf price after discount", "USD"),
        "discount_pct": ("Promotion depth", "fraction"), "promo_flag": ("Promotion active", "0/1"), "holiday_flag": ("Holiday / peak day", "0/1"),
        "avg_temp_c": ("Average regional temperature", "deg C"), "stockout_flag": ("Stock-out occurred", "0/1"), "revenue": ("units_sold x unit_price", "USD"),
        "category": ("Product category", "category"), "brand_tier": ("Brand tier", "category"), "base_price": ("2022 base price", "USD"),
        "unit_cost": ("Unit cost", "USD"), "pack_size": ("Units per pack", "count"), "shelf_life_days": ("Shelf life", "days"),
        "supplier_lead_time_days": ("Replenishment lead time", "days"), "launch_year": ("Year launched", "year"),
        "customer_id": ("Customer key", "ID"), "snapshot_date": ("Feature cut-off date", "date"), "age_band": ("Age band", "category"),
        "loyalty_tier": ("Loyalty tier at snapshot", "category"), "tenure_months": ("Months since first purchase", "months"),
        "orders_last_12m": ("Orders in 12 months to snapshot", "count"), "orders_last_3m": ("Orders in 3 months to snapshot", "count"),
        "days_since_last_order": ("Recency at snapshot", "days"), "avg_order_value": ("Average order value", "USD"),
        "web_visits_last_30d": ("Site visits, 30 days to snapshot", "count"), "email_open_rate": ("Email open rate", "fraction"),
        "preferred_category": ("Most purchased category", "category"), "purchased_next_90d": ("TARGET: bought in 90 days after snapshot", "0/1")}
save(hs, "historical_sales.csv"); save(cf, "customer_features.csv"); save(pf, "product_features.csv")
write_dictionary({"historical_sales.csv": hs, "customer_features.csv": cf, "product_features.csv": pf}, meta)
