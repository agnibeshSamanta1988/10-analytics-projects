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


rng = np.random.default_rng(202)
days = pd.date_range(START, END)
D = len(days)
REG = ["Northeast", "Southeast", "Midwest", "Southwest", "West", "Pacific NW", "Mountain", "Plains"]
SIZE = np.array([1.35, 1.2, 1.1, .95, 1.4, .7, .55, .5])
# channel: mean weekly national spend, adstock decay, half-saturation (x mean), max weekly incremental revenue, CPM, CTR, lead rate
CH = {"TV": (230e3, .65, 1.0, 520e3, 22, .0004, .020), "Paid Search": (150e3, .15, 1.1, 520e3, 38, .035, .090),
      "Paid Social": (140e3, .35, .9, 360e3, 9, .011, .050), "YouTube": (80e3, .50, .8, 200e3, 12, .006, .028),
      "Display": (65e3, .40, .6, 80e3, 4, .0012, .015), "Affiliate": (40e3, .10, 1.0, 100e3, 15, .020, .070),
      "Email": (9e3, .20, 1.2, 70e3, 3, .028, .060), "Out-of-Home": (45e3, .55, .7, 60e3, 8, .0003, .010)}
names = list(CH)
week = (np.arange(D) + days[0].dayofweek) // 7          # Monday-aligned weeks
W = week.max() + 1
doy = days.day_of_year.values
month = days.month.values
season = 1 + .08 * np.sin(2 * np.pi * (doy - 100) / 365) + np.where(month == 11, .14, 0) + np.where(month == 12, .24, 0) - np.where(month == 1, .08, 0)
holiday = days.strftime("%m-%d").isin(["01-01", "07-04", "11-24", "11-25", "11-26", "11-27", "12-23", "12-24", "12-26"]).astype(int)
trend = 1 + .06 * np.arange(D) / 365

# daily spend per region x channel with independent flighting (the identifying variation an MMM needs)
spend = np.zeros((len(REG), len(names), D))
for r in range(len(REG)):
    for j, c in enumerate(names):
        base = CH[c][0] / 7 * SIZE[r] / SIZE.sum()
        flight = np.exp(rng.normal(0, .5, W))
        flight *= np.where(rng.random(W) < (.16 if c in ("TV", "Out-of-Home", "YouTube") else .03), .05, 1)
        flight *= np.where(rng.random(W) < .05, 1.9, 1)
        plan = season ** (1.2 if c != "Email" else .4) * (1 + (.10 if c in ("Paid Social", "YouTube") else -.03 if c == "TV" else .02) * np.arange(D) / 365)
        spend[r, j] = base * flight[week] * plan * rng.lognormal(0, .12, D)


def adstock_daily(x, weekly_decay):
    d = weekly_decay ** (1 / 7)
    out = np.empty_like(x)
    acc = x[0] * d / (1 - d)
    for i, v in enumerate(x):
        acc = v + d * acc
        out[i] = acc * (1 - d)       # normalised: same scale as spend
    return out


contrib = np.zeros_like(spend)
for r in range(len(REG)):
    for j, c in enumerate(names):
        mean_spend, decay, half, vmax = CH[c][:4]
        vmax = vmax * 2.4  # calibrates incremental revenue-ROAS to a realistic ~2-6x range
        a = adstock_daily(spend[r, j], decay)
        k = half * mean_spend / 7 * SIZE[r] / SIZE.sum()
        contrib[r, j] = (vmax / 7 * SIZE[r] / SIZE.sum()) * a ** 1.4 / (a ** 1.4 + k ** 1.4)

# sales by day x region x category
CATS = {"Beverages": (.28, 4.2), "Snacks": (.24, 3.6), "Personal Care": (.18, 8.9), "Household": (.16, 7.4),
        "Frozen": (.09, 6.1), "Pet Care": (.05, 11.5)}
promo_w = rng.random((len(REG), len(CATS), W)) < .18
rows = []
base_nat = 14.0e6 / 7
for r, reg in enumerate(REG):
    promo_share = promo_w[r].mean(0)[week]
    ar = np.zeros(D)
    shocks = rng.normal(0, .02, D)
    for i in range(1, D):
        ar[i] = .85 * ar[i - 1] + shocks[i]
    baseline = base_nat * SIZE[r] / SIZE.sum() * trend * season * (1 + .12 * holiday) * np.where(days.day_of_week >= 5, 1.12, .952) * np.exp(ar * .3)
    total = (baseline + contrib[r].sum(0)) * rng.lognormal(0, .03, D)
    for k, (cat, (share, price)) in enumerate(CATS.items()):
        pm = promo_w[r, k][week]
        rev = total * share * (1 + .14 * pm) * rng.lognormal(0, .05, D)
        p = price * (1 + .035 * np.arange(D) / 365) * np.where(pm, .85, 1)
        rows.append(pd.DataFrame({"date": days, "region": reg, "product_category": cat, "units_sold": (rev / p).round().astype(int),
                                  "avg_unit_price": p.round(2), "revenue": rev.round(2), "promo_flag": pm.astype(int), "holiday_flag": holiday}))
sales = pd.concat(rows, ignore_index=True)
# split each day-region-category total into two sales channels (online share rising over time)
yrs = (sales.date - START).dt.days / 365
online = np.clip(.18 + .035 * yrs + rng.normal(0, .025, len(sales)), .05, .6)
parts = []
for ch, share in (("Retail", 1 - online), ("Online", online)):
    x = sales.copy()
    x.insert(3, "sales_channel", ch)
    x["revenue"] = (x.revenue * share).round(2)
    x["units_sold"] = (x.units_sold * share).round().astype(int)
    parts.append(x)
sales = pd.concat(parts, ignore_index=True)

# campaigns: one flight per channel per month per objective
OBJ = ["Awareness", "Consideration", "Conversion"]
months = pd.date_range(START, END, freq="MS")
camps = []
for m in months:
    for c in names:
        for o in OBJ:
            for v in range(3):
                camps.append((f"{c} | {o} | {m:%b-%Y} | v{v+1}", c, o, m, m + pd.offsets.MonthEnd(0)))
campaigns = pd.DataFrame(camps, columns=["campaign_name", "channel", "objective", "start_date", "end_date"])
campaigns.insert(0, "campaign_id", ids("CMP", len(campaigns), 5))
campaigns["creative_format"] = rng.choice(["Video", "Static", "Carousel", "Text", "Audio-Visual"], len(campaigns))
campaigns["audience"] = rng.choice(["Prospecting", "Retargeting", "Loyalty", "Broad"], len(campaigns), p=[.4, .2, .15, .25])
quality = rng.lognormal(0, .22, len(campaigns))

# advertising_spend: daily x region x channel split into that month's 3 objective campaigns
midx = (days.year - 2022) * 12 + days.month - 1
obj_share = np.array([.25, .25, .50])
spend_parts, perf_parts = [], []
camp_index = campaigns.index.values.reshape(len(months), len(names), 3, 3)
for r, reg in enumerate(REG):
    for j, c in enumerate(names):
        for o in range(3):
            v = rng.integers(0, 3, D)
            cid = camp_index[midx, j, o, v]
            s = spend[r, j] * obj_share[o] * rng.lognormal(0, .08, D)
            spend_parts.append(pd.DataFrame({"date": days, "region": reg, "channel": c, "campaign_id": campaigns.campaign_id.values[cid], "spend_usd": s.round(2)}))
            cpm, ctr, lr = CH[c][4:]
            q = quality[cid]
            imp = rng.poisson(s / (cpm * (1 + .04 * np.arange(D) / 365) * season ** .5) * 1000)
            clk = rng.binomial(imp, np.clip(ctr * q * [.7, 1, 1.15][o] * rng.lognormal(0, .12, D), 0, 1))
            leads = rng.binomial(clk, np.clip(lr * [.5, 1, 1.4][o] * q ** .5, 0, 1))
            conv = rng.binomial(leads, np.clip(.22 * [.6, 1, 1.35][o], 0, 1))
            # platform-reported revenue over-claims, especially for lower-funnel channels
            over = {"Paid Search": 2.1, "Affiliate": 1.9, "Email": 2.3, "Display": 2.6, "Paid Social": 1.5}.get(c, .8)
            att = contrib[r, j] * obj_share[o] * over * q * rng.lognormal(0, .25, D)
            perf_parts.append(pd.DataFrame({"date": days, "region": reg, "channel": c, "campaign_id": campaigns.campaign_id.values[cid],
                                            "impressions": imp, "clicks": clk, "leads": leads, "conversions": conv,
                                            "platform_attributed_revenue": att.round(2)}))
ad = pd.concat(spend_parts, ignore_index=True)
perf = pd.concat(perf_parts, ignore_index=True)
planned = ad.groupby("campaign_id").spend_usd.sum()
campaigns["planned_budget_usd"] = (campaigns.campaign_id.map(planned).fillna(0) * rng.lognormal(0, .08, len(campaigns))).round(-1)

ad.insert(0, "spend_id", ids("AS", len(ad), 8))
perf.insert(0, "performance_id", ids("PF", len(perf), 8))
sales.insert(0, "sales_id", ids("S", len(sales), 8))
blank(rng, perf, "platform_attributed_revenue", .02); blank(rng, perf, "leads", .005)
blank(rng, campaigns, "creative_format", .03)
sp = rng.choice(len(ad), 60, replace=False); ad.loc[sp, "spend_usd"] *= 10   # decimal-point entry errors
ad = duplicate_rows(rng, ad, .003)

meta = {"campaign_id": ("Campaign key", "ID"), "campaign_name": ("Channel | objective | month | variant", "text"),
        "channel": ("Media channel", "category"), "objective": ("Campaign objective", "category"),
        "start_date": ("Flight start", "date"), "end_date": ("Flight end", "date"), "creative_format": ("Creative format", "category"),
        "audience": ("Target audience", "category"), "planned_budget_usd": ("Planned budget", "USD"), "spend_id": ("Spend record key", "ID"),
        "date": ("Calendar day", "date"), "region": ("Sales region", "category"), "spend_usd": ("Actual media spend (contains injected 10x entry errors)", "USD"),
        "performance_id": ("Performance record key", "ID"), "impressions": ("Ad impressions", "count"), "clicks": ("Clicks", "count"),
        "leads": ("Leads captured", "count"), "conversions": ("Platform-tracked conversions", "count"),
        "platform_attributed_revenue": ("Revenue claimed by the ad platform (not incremental)", "USD"), "sales_id": ("Sales record key", "ID"),
        "product_category": ("Product category", "category"), "sales_channel": ("Retail or Online", "category"), "units_sold": ("Units sold", "units"), "avg_unit_price": ("Average realised price", "USD"),
        "revenue": ("Total sales revenue", "USD"), "promo_flag": ("Price promotion active", "0/1"), "holiday_flag": ("Holiday period", "0/1")}
save(campaigns, "marketing_campaigns.csv"); save(ad, "advertising_spend.csv"); save(perf, "channel_performance.csv"); save(sales, "sales.csv")
write_dictionary({"marketing_campaigns.csv": campaigns, "advertising_spend.csv": ad, "channel_performance.csv": perf, "sales.csv": sales}, meta)

# ground truth for validation (stored outside the modelling inputs)
truth = pd.DataFrame({"channel": names, "true_incremental_revenue": contrib.sum((0, 2)), "total_spend": spend.sum((0, 2)),
                      "true_adstock_decay_weekly": [CH[c][1] for c in names]})
truth["true_roas"] = truth.true_incremental_revenue / truth.total_spend
(OUT / "_ground_truth").mkdir(exist_ok=True)
truth.to_csv(OUT / "_ground_truth" / "mmm_truth.csv", index=False)
