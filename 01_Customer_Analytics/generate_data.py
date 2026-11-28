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


rng = np.random.default_rng(101)
N_CUST = 100_000

CATS = {"Coffee & Tea": ["Coffee Beans", "Coffee Filters", "Tea", "Mugs"],
        "Kitchen": ["Cookware", "Utensils", "Small Appliances", "Storage"],
        "Personal Care": ["Shampoo", "Conditioner", "Skin Care", "Oral Care"],
        "Home": ["Candles", "Bedding", "Cleaning", "Decor"],
        "Fitness": ["Yoga Mats", "Water Bottles", "Supplements", "Activewear"]}
PRICE = {"Coffee Beans": 16, "Coffee Filters": 7, "Tea": 11, "Mugs": 14, "Cookware": 55, "Utensils": 18,
         "Small Appliances": 89, "Storage": 24, "Shampoo": 12, "Conditioner": 12, "Skin Care": 28, "Oral Care": 9,
         "Candles": 19, "Bedding": 75, "Cleaning": 10, "Decor": 34, "Yoga Mats": 32, "Water Bottles": 22,
         "Supplements": 36, "Activewear": 45}
PAIRS = {"Coffee Beans": "Coffee Filters", "Shampoo": "Conditioner", "Yoga Mats": "Water Bottles",
         "Cookware": "Utensils", "Tea": "Mugs"}
subcats = [s for v in CATS.values() for s in v]
sub_cat = {s: c for c, v in CATS.items() for s in v}

# products
per = 60
products = pd.DataFrame({"product_id": ids("P", per * len(subcats), 5), "subcategory": np.repeat(subcats, per)})
products["category"] = products.subcategory.map(sub_cat)
products["brand"] = rng.choice(["Aurora", "BasecampCo", "Meridian", "Hearth & Co", "Pure Origin", "Everyday"], len(products))
products["list_price"] = (products.subcategory.map(PRICE) * rng.lognormal(0, .25, len(products))).round(2)
products["unit_cost"] = (products.list_price * rng.uniform(.38, .66, len(products))).round(2)
products["product_name"] = products.brand + " " + products.subcategory + " " + products.product_id.str[-4:]
products["launch_date"] = START - pd.to_timedelta(rng.integers(30, 900, len(products)), "D")
products = products[["product_id", "product_name", "category", "subcategory", "brand", "list_price", "unit_cost", "launch_date"]]

# latent customer types (NOT exported)
types = np.array(["loyalist", "regular", "deal_seeker", "occasional", "one_off"])
t = rng.choice(5, N_CUST, p=[.07, .20, .18, .30, .25])
rate = np.array([9.0, 4.0, 4.5, 1.6, .4])[t] * rng.gamma(4, .25, N_CUST)          # orders per year
mean_life = np.array([1400, 900, 600, 450, 90])[t]                                # days
basket = np.array([2.2, 1.3, 1.5, .8, .5])[t]
disc_pref = np.array([.04, .07, .22, .09, .10])[t]

st = rng.choice(len(STATES), N_CUST, p=STATES.weight / STATES.weight.sum())
channel_acq = rng.choice(["Paid Search", "Paid Social", "Organic", "Referral", "Marketplace", "Retail Store"], N_CUST,
                         p=[.2, .22, .24, .1, .11, .13])
span = (END - START).days
signup = (rng.beta(1.05, 1.35, N_CUST) * (span - 30)).astype(int)
age = np.clip(rng.normal(39, 13, N_CUST), 18, 80).round()
income = rng.choice(["<40K", "40-75K", "75-120K", "120K+"], N_CUST, p=[.22, .34, .28, .16])
rate = rate * np.where(channel_acq == "Referral", 1.18, 1) * np.where(income == "120K+", 1.08, 1)
loyalty = rng.random(N_CUST) < np.array([.80, .55, .40, .22, .08])[t]
customers = pd.DataFrame({"customer_id": ids("C", N_CUST), "signup_date": START + pd.to_timedelta(signup, "D"), "age": age,
                          "gender": rng.choice(["Female", "Male", "Non-binary/Undisclosed"], N_CUST, p=[.55, .42, .03]),
                          "city": STATES.city.values[st], "state": STATES.state.values[st], "region": STATES.region.values[st],
                          "income_band": income, "acquisition_channel": channel_acq,
                          "loyalty_member": loyalty.astype(int), "email_opt_in": (rng.random(N_CUST) < .62).astype(int)})

# orders: first order at signup, repeats while the customer is "alive"
life = np.minimum(rng.exponential(mean_life), span - signup)
n_orders = 1 + rng.poisson(rate * life / 365)
oc = np.repeat(np.arange(N_CUST), n_orders)
first = np.r_[True, oc[1:] != oc[:-1]]
day = signup[oc] + np.where(first, 0, (rng.random(len(oc)) * life[oc]).astype(int))
# seasonality: pull some repeat orders into Nov/Dec and thin January
dates = pd.DatetimeIndex(START + pd.to_timedelta(day, "D"))
move = (~first) & (rng.random(len(oc)) < .13)
hol = pd.to_datetime(dict(year=dates.year, month=11, day=1)) + pd.to_timedelta(rng.integers(0, 55, len(oc)), "D")
hol_day = (hol - START).dt.days.to_numpy()
ok = move & (hol_day >= signup[oc]) & (hol_day <= signup[oc] + life[oc])
day = np.where(ok, hol_day, day)
ts = START + pd.to_timedelta(day, "D") + pd.to_timedelta(np.clip(rng.normal(15, 4, len(oc)), 0, 23.9) * 3600, "s").round("s")
retail = channel_acq[oc] == "Retail Store"
u = rng.random(len(oc))
chan = np.where(retail, np.where(u < .7, "Store", np.where(u < .85, "Web", "Mobile App")),
                np.where(u < .55, "Web", np.where(u < .85, "Mobile App", "Store")))
orders = pd.DataFrame({"c": oc, "order_timestamp": ts, "channel": chan,
                       "payment_method": rng.choice(["Credit Card", "Debit Card", "Digital Wallet", "Gift Card"], len(oc), p=[.48, .24, .23, .05])})
orders = orders.sort_values("order_timestamp").reset_index(drop=True)
orders["order_id"] = ids("O", len(orders), 8)

# order lines with segment category taste and product affinity
n_items = 1 + rng.poisson(basket[t[orders.c]] * .6)
oi = np.repeat(np.arange(len(orders)), n_items)
taste = rng.dirichlet(np.full(len(CATS), 1.2), N_CUST)
cum = taste.cumsum(1)
cat_i = (rng.random(len(oi))[:, None] > cum[orders.c.values[oi]]).sum(1).clip(0, 4)
sub_i = cat_i * 4 + rng.choice(4, len(oi), p=[.34, .22, .24, .20])
extra_o, extra_s = [], []
for a, b in PAIRS.items():
    m = (sub_i == subcats.index(a)) & (rng.random(len(oi)) < .45)
    extra_o.append(oi[m]); extra_s.append(np.full(m.sum(), subcats.index(b)))
oi = np.r_[oi, np.concatenate(extra_o)]
sub_i = np.r_[sub_i, np.concatenate(extra_s)]
zipf = 1 / np.arange(1, per + 1) ** .8
pidx = sub_i * per + rng.choice(per, len(oi), p=zipf / zipf.sum())
cust = orders.c.values[oi]
month = pd.DatetimeIndex(orders.order_timestamp).month.values[oi]
disc = np.where(rng.random(len(oi)) < disc_pref[t[cust]] * 2.2 + np.isin(month, [11, 12]) * .15,
                rng.choice([.10, .15, .20, .30], len(oi), p=[.4, .3, .2, .1]), 0.0)
qty = 1 + rng.poisson(.25, len(oi))
price = products.list_price.values[pidx] * (1 + .03 * (pd.DatetimeIndex(orders.order_timestamp).year.values[oi] - 2022))
tx = pd.DataFrame({"order_id": orders.order_id.values[oi], "customer_id": customers.customer_id.values[cust],
                   "product_id": products.product_id.values[pidx], "order_timestamp": orders.order_timestamp.values[oi],
                   "channel": orders.channel.values[oi], "payment_method": orders.payment_method.values[oi],
                   "quantity": qty, "unit_price": price.round(2), "discount_pct": disc})
tx = tx.sort_values(["order_timestamp", "order_id"]).reset_index(drop=True)
tx.insert(0, "transaction_line_id", ids("L", len(tx), 8))

# data-quality challenges: bulk orders (outliers), missing values, double-loaded rows
bulk = rng.choice(len(tx), int(len(tx) * .0006), replace=False)
tx.loc[bulk, "quantity"] = rng.integers(25, 120, len(bulk))
tx["line_revenue"] = (tx.quantity * tx.unit_price * (1 - tx.discount_pct)).round(2)
blank(rng, tx, "payment_method", .015)
tx = duplicate_rows(rng, tx, .004)
blank(rng, customers, "age", .04); blank(rng, customers, "income_band", .07); blank(rng, customers, "gender", .02)

meta = {
    "customer_id": ("Unique customer key", "ID"), "signup_date": ("Date of first purchase / account creation", "date"),
    "age": ("Customer age", "years"), "gender": ("Self-reported gender", "category"), "city": ("Primary metro", "text"),
    "state": ("US state code", "code"), "region": ("US census region", "category"), "income_band": ("Household income band", "USD"),
    "acquisition_channel": ("Channel that acquired the customer", "category"), "loyalty_member": ("Loyalty programme member", "0/1"),
    "email_opt_in": ("Consented to marketing email", "0/1"), "product_id": ("Unique product key", "ID"),
    "product_name": ("Product display name", "text"), "category": ("Product category", "category"),
    "subcategory": ("Product subcategory", "category"), "brand": ("Product brand (fictional)", "category"),
    "list_price": ("Base list price (2022)", "USD"), "unit_cost": ("Landed unit cost", "USD"), "launch_date": ("Launch date", "date"),
    "transaction_line_id": ("Unique order-line key (duplicates are injected double-loads)", "ID"), "order_id": ("Order key", "ID"),
    "order_timestamp": ("Order date and time", "datetime"), "channel": ("Sales channel", "category"),
    "payment_method": ("Payment type", "category"), "quantity": ("Units on the line (includes rare bulk orders)", "units"),
    "unit_price": ("Price per unit before discount", "USD"), "discount_pct": ("Discount applied", "fraction"),
    "line_revenue": ("quantity x unit_price x (1 - discount)", "USD")}
save(customers, "customers.csv"); save(tx, "transactions.csv"); save(products, "products.csv")
write_dictionary({"customers.csv": customers, "transactions.csv": tx, "products.csv": products}, meta)
