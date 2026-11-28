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


rng = np.random.default_rng(707)
weeks = pd.date_range("2022-01-03", periods=208, freq="W-MON")
W, NP = len(weeks), 80
REG = ["Northeast", "South", "Midwest", "West", "Southwest", "Northwest"]
SEG = ["Value", "Mainstream", "Premium"]
CATS = {"Snacks": (3.2, -2.2), "Beverages": (4.5, -1.9), "Dairy Alternatives": (4.0, -1.6), "Coffee": (9.5, -1.4), "Household": (7.5, -2.4)}
pid = ids("PR", NP, 3)
cat = np.repeat(list(CATS), NP // len(CATS))
group = np.arange(NP) // 4                                 # substitute sets of four
base_price = np.array([CATS[c][0] for c in cat]) * rng.lognormal(0, .18, NP)
own_e = np.array([CATS[c][1] for c in cat]) + rng.normal(0, .25, NP)
base_cost = base_price * rng.uniform(.52, .66, NP)
seg_mult = np.array([1.35, 1.0, .65])
seg_size = np.array([.34, .45, .21])
reg_mult = np.array([.9, 1.1, 1.0, .88, 1.08, .95])
reg_size = np.array([1.25, 1.2, 1.0, 1.15, .75, .6])

t = np.arange(W)
woy = weeks.isocalendar().week.to_numpy().astype(float)
cost_idx = {c: np.exp(np.cumsum(rng.normal(.0008, .012, W))) for c in CATS}        # commodity cost drivers
cost = np.stack([base_cost[p] * cost_idx[cat[p]] * np.exp(np.repeat(rng.normal(0, .07, W // 8 + 1), 8)[:W] + rng.normal(0, .008, W)) for p in range(NP)])   # product x week; supplier contracts reset every 8 weeks

price = np.empty((NP, 6, W)); disc = np.zeros((NP, 6, W)); promo_type = np.full((NP, 6, W), "None", dtype=object)
comp = np.empty((NP, 6, 3, W))
demand_shock = np.empty((NP, 6, W))
season = np.stack([1 + {"Snacks": .08, "Beverages": .22, "Dairy Alternatives": .05, "Coffee": -.12, "Household": .02}[cat[p]] * np.cos(2 * np.pi * (woy - {"Coffee": 28, "Household": 14}.get(cat[p], 28)) / 52) for p in range(NP)])
for p in range(NP):
    for r in range(6):
        u = np.zeros(W)
        e = rng.normal(0, .09, W)
        for i in range(1, W):
            u[i] = .6 * u[i - 1] + e[i]
        demand_shock[p, r] = u
        # shelf price: cost pass-through + periodic list-price tests + managers pricing up when they expect demand
        test = np.repeat(rng.choice([-.08, -.04, 0, 0, .04, .08], W // 6 + 1), 6)[:W]
        regular = base_price[p] * (cost[p] / base_cost[p]) ** .7 * np.exp(test + .22 * u + rng.normal(0, .01, W))
        on = rng.random(W) < .11
        depth = np.where(on, rng.choice([.10, .20, .30], W, p=[.4, .42, .18]), 0.0)
        disc[p, r] = depth
        promo_type[p, r] = np.where(on, rng.choice(["Price Only", "Feature", "Display", "Feature+Display"], W, p=[.4, .25, .2, .15]), "None")
        price[p, r] = regular * (1 - depth)
        for k in range(3):
            level = [0.97, 1.03, 1.10][k]
            cp = np.where(rng.random(W) < .08, .85, 1.0)
            comp[p, r, k] = base_price[p] * level * (cost[p] / base_cost[p]) ** .6 * np.exp(np.repeat(rng.normal(0, .045, W // 4 + 1), 4)[:W]) * cp

OWN_CROSS, COMP_E = .45, .55
LIFT = {"None": 0.0, "Price Only": 0.0, "Feature": .16, "Display": .20, "Feature+Display": .38}
lift = np.vectorize(LIFT.get)(promo_type).astype(float)
rel = np.log(price / base_price[:, None, None])
rows = []
truth = []
for p in range(NP):
    mates = [q for q in range(group[p] * 4, group[p] * 4 + 4) if q != p]
    cross = rel[mates].mean(0)                                              # 6 x W
    comp_rel = np.log(comp[p].mean(1) / base_price[p])                      # 6 x W
    pop = rng.lognormal(0, .45)
    for s in range(3):
        for r in range(6):
            e = own_e[p] * seg_mult[s] * reg_mult[r]
            mu = (np.log(95 * pop * reg_size[r] * seg_size[s]) + e * rel[p, r] + OWN_CROSS * cross[r] + COMP_E * comp_rel[r]
                  + lift[p, r] + np.log(season[p]) + .02 * t / 52 + demand_shock[p, r])
            q = rng.poisson(np.exp(mu + rng.normal(0, .08, W)))
            rows.append(pd.DataFrame({"week_start": weeks, "product_id": pid[p], "region": REG[r], "customer_segment": SEG[s], "units_sold": q,
                                      "unit_price": price[p, r].round(2)}))
            truth.append((pid[p], REG[r], SEG[s], e))
sales = pd.concat(rows, ignore_index=True)
sales["revenue"] = (sales.units_sold * sales.unit_price).round(2)
sales.insert(0, "sales_id", ids("PS", len(sales), 7))

P_, R_, T_ = np.meshgrid(np.arange(NP), np.arange(6), np.arange(W), indexing="ij")
pp = pd.DataFrame({"week_start": weeks[T_.ravel()], "product_id": pid[P_.ravel()], "region": np.array(REG)[R_.ravel()],
                   "regular_price": (price / (1 - disc)).ravel().round(2), "selling_price": price.ravel().round(2), "discount_pct": disc.ravel(),
                   "unit_cost": cost[P_.ravel(), T_.ravel()].round(3), "product_name": [f"{cat[p]} item {p + 1}" for p in P_.ravel()],
                   "category": cat[P_.ravel()], "substitute_group": np.array([f"G{g:02d}" for g in group])[P_.ravel()]})
pp.insert(0, "price_id", ids("PP", len(pp), 7))
P2, R2, K2, T2 = np.meshgrid(np.arange(NP), np.arange(6), np.arange(3), np.arange(W), indexing="ij")
cdf = pd.DataFrame({"week_start": weeks[T2.ravel()], "product_id": pid[P2.ravel()], "region": np.array(REG)[R2.ravel()],
                    "competitor": np.array(["DiscountCo", "MetroMart", "FreshPeak"])[K2.ravel()], "competitor_price": comp.ravel().round(2)})
cdf.insert(0, "competitor_price_id", ids("CP", len(cdf), 7))
on = pp[pp.discount_pct > 0]
promos = pd.DataFrame({"week_start": on.week_start, "product_id": on.product_id, "region": on.region, "discount_pct": on.discount_pct,
                       "promo_type": promo_type.ravel()[on.index]}).reset_index(drop=True)
promos["promo_cost_usd"] = np.where(promos.promo_type.str.contains("Feature|Display"), rng.uniform(40, 160, len(promos)), 0).round(2)
promos.insert(0, "promotion_id", ids("PM", len(promos), 6))

blank(rng, cdf, "competitor_price", .035)
bad = rng.choice(len(sales), 120, replace=False); sales.loc[bad, "units_sold"] *= 15; sales.loc[bad, "revenue"] = (sales.loc[bad, "units_sold"] * sales.loc[bad, "unit_price"]).round(2)
sales = duplicate_rows(rng, sales, .002)

meta = {"sales_id": ("Sales record key", "ID"), "week_start": ("Week commencing", "date"), "product_id": ("Product key", "ID"), "region": ("Region", "category"),
        "customer_segment": ("Shopper segment", "category"), "units_sold": ("Units sold (rare bulk orders)", "units"), "unit_price": ("Realised shelf price", "USD"),
        "revenue": ("units x price", "USD"), "price_id": ("Price record key", "ID"), "regular_price": ("Price before promotion", "USD"), "selling_price": ("Price charged", "USD"),
        "discount_pct": ("Temporary price reduction", "fraction"), "unit_cost": ("Landed cost (follows commodity index)", "USD"), "product_name": ("Product name", "text"),
        "category": ("Category", "category"), "substitute_group": ("Set of close substitutes", "ID"), "competitor_price_id": ("Competitor record key", "ID"),
        "competitor": ("Competitor (fictional)", "category"), "competitor_price": ("Observed competitor price", "USD"), "promotion_id": ("Promotion key", "ID"),
        "promo_type": ("Mechanic", "category"), "promo_cost_usd": ("Fixed cost of feature/display", "USD")}
save(pp, "product_prices.csv"); save(sales, "sales_transactions.csv"); save(cdf, "competitor_prices.csv"); save(promos, "promotions.csv")
write_dictionary({"product_prices.csv": pp, "sales_transactions.csv": sales, "competitor_prices.csv": cdf, "promotions.csv": promos}, meta)
(OUT / "_ground_truth").mkdir(exist_ok=True)
pd.DataFrame(truth, columns=["product_id", "region", "customer_segment", "true_own_elasticity"]).to_csv(OUT / "_ground_truth" / "elasticity_truth.csv", index=False)
