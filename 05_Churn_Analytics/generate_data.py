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


rng = np.random.default_rng(505)
N, M = 30_000, 48                                   # customers, months (Jan-2022 .. Dec-2025)
months = pd.date_range(START, END, freq="MS")
start_m = np.where(rng.random(N) < .45, 0, rng.integers(0, M - 3, N))
prior_tenure = np.where(start_m == 0, rng.integers(0, 36, N), 0)
contract = rng.choice(["Monthly", "Annual", "Two-Year"], N, p=[.62, .28, .10])
plan = rng.choice(["Basic", "Standard", "Premium"], N, p=[.38, .42, .20])
price = pd.Series(plan).map({"Basic": 12.0, "Standard": 22.0, "Premium": 38.0}).to_numpy()
pay = rng.choice(["Credit Card", "Debit Card", "Bank Transfer", "Digital Wallet"], N, p=[.45, .25, .18, .12])
autopay = (rng.random(N) < .62).astype(int)
acq = rng.choice(["Direct", "Paid Search", "Paid Social", "Referral", "Partner"], N, p=[.28, .2, .22, .15, .15])
base_eng = rng.normal(0, 1, N)                      # latent engagement propensity (not exported)

mood = base_eng + rng.normal(0, .3, N)
alive = np.zeros(N, bool)
tenure = prior_tenure.copy()
cur_price = price.copy()
offered = np.zeros(N, int)
protect = np.zeros(N)
act_rows, sub_rows = [], []
RETENTION_MONTHS = [30, 36, 42]                     # randomised retention-offer waves (Jul-24, Jan-25, Jul-25)
offer_log = []
for m in range(M):
    new = np.where(start_m == m)[0]
    alive[new] = True
    sub_rows.append((new, m, np.full(len(new), "start", object), cur_price[new].copy()))
    idx = np.where(alive)[0]
    # latent satisfaction drifts; shocks push some customers into a decline that precedes cancellation
    shock = (rng.random(N) < .035) * rng.uniform(.8, 2.2, N)
    mood = .82 * mood + .18 * base_eng - shock + rng.normal(0, .22, N)
    if m == 24:                                     # price increase on Basic/Standard in Jan-2024
        up = alive & (plan != "Premium") & (contract == "Monthly")
        cur_price[up] *= 1.12
        mood[up] -= .25
        who = np.where(up)[0]
        sub_rows.append((who, m, np.full(len(who), "price_change", object), cur_price[who].copy()))
    z = mood[idx]
    logins = rng.poisson(np.exp(2.3 + .45 * z).clip(0, 80))
    sessions_min = np.round(logins * rng.gamma(4, 3.5, len(idx)) * np.exp(.08 * z), 1)
    features = np.clip(np.round(3.5 + 1.1 * z + rng.normal(0, 1, len(idx))), 0, 10)
    tickets = rng.poisson(np.exp(-1.9 - .55 * z).clip(0, 4))
    complaints = rng.binomial(tickets, np.clip(.3 - .09 * z, .05, .8))
    late = (rng.random(len(idx)) < np.clip(.04 - .01 * z + .05 * (1 - autopay[idx]), .005, .4)).astype(int)
    nps = np.where(rng.random(len(idx)) < .12, np.clip(np.round(7 + 1.7 * z + rng.normal(0, 1.5, len(idx))), 0, 10), np.nan)
    # randomised retention offer among active monthly customers in the offer waves
    offer = np.zeros(len(idx), int)
    if m in RETENTION_MONTHS:
        elig = (contract[idx] == "Monthly") & (tenure[idx] >= 3)
        offer = (elig & (rng.random(len(idx)) < .5)).astype(int)
        for i, o, e in zip(idx, offer, elig):
            if e:
                offer_log.append((i, m, int(o)))
        # offer helps disengaging customers, slightly harms very content ones (reminds them to review spend)
        protect[idx[offer == 1]] = np.where(mood[idx[offer == 1]] < .2, .75, -.12)
    act_rows.append(pd.DataFrame({"c": idx, "activity_month": months[m], "logins": logins, "session_minutes": sessions_min, "features_used": features,
                                  "support_tickets": tickets, "complaints": complaints, "late_payment": late, "nps_response": nps,
                                  "monthly_charge": cur_price[idx].round(2)}))
    # monthly cancellation hazard
    renew = (contract[idx] == "Monthly") | ((tenure[idx] % np.where(contract[idx] == "Annual", 12, 24)) == np.where(contract[idx] == "Annual", 11, 23))
    lp = (-4.25 - 1.05 * z - .25 * (z < -1) + .45 * complaints + .55 * late - .35 * autopay[idx] - .5 * np.minimum(tenure[idx], 36) / 36
          + .012 * (cur_price[idx] - 22) + np.where(contract[idx] == "Monthly", .35, -.2) - protect[idx])
    hz = 1 / (1 + np.exp(-lp))
    hz = np.where(renew, hz, hz * .12)
    churn = (rng.random(len(idx)) < hz) & (m < M - 1) & (tenure[idx] >= 1)
    gone = idx[churn]
    if len(gone):
        reason = np.where(mood[gone] < -1, "Low usage / value", np.where(rng.random(len(gone)) < .3, "Price", np.where(rng.random(len(gone)) < .35, "Service issues", "Competitor")))
        s = pd.DataFrame({"c": gone, "m": m, "r": reason})
        sub_rows.append((gone, m, np.full(len(gone), "cancel", object), cur_price[gone].copy(), reason))
        alive[gone] = False
    # renewals / plan moves for survivors
    surv = idx[~churn]
    ren = surv[(contract[surv] != "Monthly") & ((tenure[surv] % np.where(contract[surv] == "Annual", 12, 24)) == np.where(contract[surv] == "Annual", 11, 23))]
    sub_rows.append((ren, m, np.full(len(ren), "renewal", object), cur_price[ren].copy()))
    up = surv[(rng.random(len(surv)) < .006 + .006 * (mood[surv] > .8)) & (plan[surv] != "Premium")]
    sub_rows.append((up, m, np.full(len(up), "upgrade", object), cur_price[up].copy()))
    # monthly billing events
    sub_rows.append((surv, m, np.full(len(surv), "billing", object), cur_price[surv].copy()))
    protect *= .8
    tenure[idx] += 1

cid = ids("C", N)
activity = pd.concat(act_rows, ignore_index=True)
activity.insert(0, "customer_id", cid[activity.pop("c").to_numpy()])
activity.insert(0, "activity_id", ids("A", len(activity), 8))
subs = []
for row in sub_rows:
    c, m, ev, pr = row[:4]
    if len(c):
        d = pd.DataFrame({"customer_id": cid[c], "event_date": months[m] + pd.Timedelta(days=0), "event_type": ev, "monthly_charge": pr.round(2),
                          "cancel_reason": row[4] if len(row) > 4 else None})
        d["event_date"] += pd.to_timedelta(rng.integers(0, 28, len(d)), "D")
        subs.append(d)
subs = pd.concat(subs, ignore_index=True)
offers = pd.DataFrame(offer_log, columns=["c", "m", "offered"])
off = pd.DataFrame({"customer_id": cid[offers.c], "event_date": months[offers.m], "event_type": np.where(offers.offered == 1, "retention_offer", "retention_holdout"),
                    "monthly_charge": np.nan, "cancel_reason": None})
subs = pd.concat([subs, off], ignore_index=True).sort_values(["event_date", "customer_id"]).reset_index(drop=True)
subs.insert(0, "event_id", ids("E", len(subs), 8))

st = rng.choice(len(STATES), N, p=STATES.weight / STATES.weight.sum())
signup = np.array([months[s] for s in start_m], dtype="datetime64[ns]") - (prior_tenure * 30.4).astype("timedelta64[D]")
prof = pd.DataFrame({"customer_id": cid, "signup_date": pd.to_datetime(signup).normalize(), "age": np.clip(rng.normal(41, 13, N), 18, 80).round(),
                     "gender": rng.choice(["Female", "Male", "Undisclosed"], N, p=[.5, .47, .03]), "state": STATES.state.values[st],
                     "region": STATES.region.values[st], "acquisition_channel": acq, "plan_at_signup": plan, "contract_type": contract,
                     "payment_method": pay, "autopay_enrolled": autopay, "household_size": rng.integers(1, 6, N)})
blank(rng, prof, "age", .04); blank(rng, prof, "household_size", .08); blank(rng, activity, "session_minutes", .01)
odd = rng.choice(len(activity), 150, replace=False); activity.loc[odd, "logins"] = rng.integers(500, 2000, 150)    # bot / tracking faults
activity = duplicate_rows(rng, activity, .002)

meta = {"activity_id": ("Monthly activity record key", "ID"), "customer_id": ("Customer key", "ID"), "activity_month": ("Month (first day)", "date"),
        "logins": ("Logins in month (rare tracking faults)", "count"), "session_minutes": ("Minutes of use", "minutes"), "features_used": ("Distinct features used", "count 0-10"),
        "support_tickets": ("Service contacts", "count"), "complaints": ("Formal complaints", "count"), "late_payment": ("Payment late", "0/1"),
        "nps_response": ("Survey score when answered", "0-10"), "monthly_charge": ("Subscription price billed", "USD/month"),
        "event_id": ("Subscription event key", "ID"), "event_date": ("Event date", "date"),
        "event_type": ("start, billing, renewal, upgrade, price_change, cancel, retention_offer, retention_holdout", "category"),
        "cancel_reason": ("Stated reason (cancel events only)", "category"), "signup_date": ("Original signup", "date"), "age": ("Age", "years"),
        "gender": ("Gender", "category"), "state": ("US state", "code"), "region": ("US region", "category"), "acquisition_channel": ("Source", "category"),
        "plan_at_signup": ("Initial plan", "category"), "contract_type": ("Contract term", "category"), "payment_method": ("Payment method", "category"),
        "autopay_enrolled": ("Auto-pay on", "0/1"), "household_size": ("People in household", "count")}
save(activity, "customer_activity.csv"); save(prof, "customer_profiles.csv"); save(subs, "subscription_history.csv")
write_dictionary({"customer_activity.csv": activity, "customer_profiles.csv": prof, "subscription_history.csv": subs}, meta)
