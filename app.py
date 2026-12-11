"""
Water Supply Interruption Analytics Dashboard
Barangay San Andres, Bunawan, Agusan del Sur
Capstone Project 1 - BSIS 3A - Data Mining-Driven Decision Support System

Run:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, silhouette_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

st.set_page_config(page_title="Water Supply Interruption Analytics",
                   page_icon="💧", layout="wide")

BLUE = "#0066CC"
SAMPLE_PATH = Path(__file__).parent / "sample_water_system_data.csv"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MODULES = ["Overview", "1. Data Exploration", "2. Data Mining Analysis",
           "3. Interactive Visualization", "4. Interpretation and Insights",
           "5. Decision Support", "6. Reporting"]

# ----------------------------------------------------------------------------
# DATA LOADING AND PREPARATION
# ----------------------------------------------------------------------------
OPTIONAL_DEFAULTS = {
    "water_availability_status": "Not recorded", "interruption_start_time": np.nan,
    "interruption_end_time": np.nan, "interruption_duration_hours": np.nan,
    "reported_cause": "Not recorded", "equipment_status": "Normal",
    "maintenance_activity": "No", "affected_area": "Not recorded"}


def _to_binary(v):
    return 1 if str(v).strip().lower() in ("1", "1.0", "yes", "y", "true") else 0


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    for c in ("date", "interruption_occurred"):
        if c not in df.columns:
            raise ValueError(f"Required column '{c}' is missing from the CSV.")
    for c, v in OPTIONAL_DEFAULTS.items():
        if c not in df.columns:
            df[c] = v
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = (df.dropna(subset=["date"]).drop_duplicates(subset="date")
            .sort_values("date").reset_index(drop=True))
    df["interruption_occurred"] = df["interruption_occurred"].map(_to_binary).astype(int)
    dur = pd.to_numeric(df["interruption_duration_hours"], errors="coerce")
    st_, en_ = (pd.to_numeric(df["interruption_start_time"], errors="coerce"),
                pd.to_numeric(df["interruption_end_time"], errors="coerce"))
    dur = dur.fillna(en_ - st_)
    dur[dur < 0] = np.nan                       # invalid durations
    dur[df["interruption_occurred"] == 0] = 0.0
    df["interruption_duration_hours"] = dur
    for c in ("reported_cause", "equipment_status", "maintenance_activity",
              "affected_area", "water_availability_status"):
        df[c] = df[c].fillna("Not recorded").astype(str)
    df["month"] = df["date"].dt.to_period("M").astype(str)
    df["weekday"] = pd.Categorical(df["date"].dt.day_name(), WEEKDAYS, ordered=True)
    df["week"] = df["date"].dt.to_period("W").dt.start_time
    return df


@st.cache_data(show_spinner=False)
def load_csv(file_or_path):
    return prepare(pd.read_csv(file_or_path))


# ----------------------------------------------------------------------------
# DATA MINING
# ----------------------------------------------------------------------------
FEATURES = ["day_of_week", "month_num", "interruption_today", "interruptions_last3",
            "interruptions_last7", "duration_today", "avg_duration_last3",
            "equipment_level", "maintenance_today"]
FEATURE_LABELS = {
    "day_of_week": "Day of week", "month_num": "Month",
    "interruption_today": "Interruption today", "interruptions_last3": "Interruptions (last 3 days)",
    "interruptions_last7": "Interruptions (last 7 days)", "duration_today": "Duration today (hrs)",
    "avg_duration_last3": "Avg duration (last 3 days)", "equipment_level": "Equipment status level",
    "maintenance_today": "Maintenance today"}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Only information available up to and including 'today' is used (no future leakage)."""
    x = df["interruption_occurred"]
    dur = df["interruption_duration_hours"].fillna(0)
    f = pd.DataFrame(index=df.index)
    f["day_of_week"] = df["date"].dt.dayofweek
    f["month_num"] = df["date"].dt.month
    f["interruption_today"] = x
    f["interruptions_last3"] = x.rolling(3, min_periods=1).sum()
    f["interruptions_last7"] = x.rolling(7, min_periods=1).sum()
    f["duration_today"] = dur
    f["avg_duration_last3"] = dur.rolling(3, min_periods=1).mean()
    f["equipment_level"] = (df["equipment_status"].str.lower()
                            .map({"normal": 0, "needs inspection": 1, "under repair": 2}).fillna(0))
    f["maintenance_today"] = (df["maintenance_activity"].str.lower() == "yes").astype(int)
    return f


def _metrics(y_true, y_pred):
    return {"Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "F1-Score": f1_score(y_true, y_pred, zero_division=0)}


@st.cache_data(show_spinner="Training classification models...")
def run_classification(df: pd.DataFrame, test_size: float = 0.2):
    f = build_features(df)
    y = df["interruption_occurred"].shift(-1)          # next-day label
    labelled = y.notna()
    X_l, y_l = f.loc[labelled, FEATURES], y[labelled].astype(int)
    dates_l = df.loc[labelled, "date"]
    if len(X_l) < 30 or y_l.nunique() < 2:
        return None
    split = int(len(X_l) * (1 - test_size))             # chronological split
    X_tr, X_te, y_tr, y_te = X_l.iloc[:split], X_l.iloc[split:], y_l.iloc[:split], y_l.iloc[split:]
    if y_tr.nunique() < 2:
        return None
    # Hyperparameters are tuned with time-series cross-validation on the TRAINING data only
    cv = TimeSeriesSplit(n_splits=3)
    grids = {
        "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=42),
                          {"max_depth": [2, 3, 4, 5], "min_samples_leaf": [3, 5, 10]}),
        "Random Forest": (RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
                          {"max_depth": [3, 5, 7], "min_samples_leaf": [3, 5]})}
    models = {n: GridSearchCV(est, g, cv=cv, scoring="f1", n_jobs=1) for n, (est, g) in grids.items()}
    out = {"models": {}, "n_train": len(X_tr), "n_test": len(X_te),
           "test_start": dates_l.iloc[split], "test_end": dates_l.iloc[-1],
           "train_end": dates_l.iloc[split - 1], "params": {}}
    rows = []
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        out["params"][name] = m.best_params_
        m = m.best_estimator_
        models[name] = m
        pred = m.predict(X_te)
        res = _metrics(y_te, pred)
        rows.append({"Model": name, **res})
        out["models"][name] = {
            "cm": confusion_matrix(y_te, pred, labels=[0, 1]),
            "importance": pd.Series(m.feature_importances_, index=FEATURES)
                            .rename(FEATURE_LABELS).sort_values(),
            "tomorrow_proba": float(m.predict_proba(f[FEATURES].iloc[[-1]])[0][1]),
            "predictions": pd.DataFrame({"date": dates_l.iloc[split:].dt.date.values,
                                         "actual_next_day": y_te.values, "predicted_next_day": pred}),
            "metrics": res}
    out["tree_rules"] = export_text(models["Decision Tree"],
                                    feature_names=[FEATURE_LABELS[c] for c in FEATURES])
    out["results"] = pd.DataFrame(rows).set_index("Model")
    # Baselines so the metrics can be judged honestly
    out["baseline_majority"] = max(y_te.mean(), 1 - y_te.mean())
    out["baseline_persistence"] = accuracy_score(y_te, X_te["interruption_today"])
    out["test_positive_rate"] = float(y_te.mean())
    best = out["results"].sort_values(["F1-Score", "Recall"], ascending=False).index[0]
    out["best_model"] = best
    p = out["models"][best]["tomorrow_proba"]
    out["risk_level"] = "High" if p >= 0.6 else ("Medium" if p >= 0.3 else "Low")
    out["latest_date"] = df["date"].iloc[-1]
    return out


CLUSTER_FEATURES = ["interruption_today", "duration_today", "interruptions_last7", "equipment_level"]


@st.cache_data(show_spinner="Running K-Means...")
def run_clustering(df: pd.DataFrame, k: int):
    f = build_features(df)[CLUSTER_FEATURES]
    if len(f) < 30 or f.nunique().max() < 2:
        return None
    Xs = StandardScaler().fit_transform(f)
    ks = list(range(2, min(7, len(f) // 10 + 1)))
    elbow = pd.DataFrame({"k": ks, "inertia": [KMeans(n_clusters=i, n_init=10, random_state=42)
                                                .fit(Xs).inertia_ for i in ks]})
    sil = pd.DataFrame({"k": ks, "silhouette": [silhouette_score(
        Xs, KMeans(n_clusters=i, n_init=10, random_state=42).fit_predict(Xs)) for i in ks]})
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(Xs)
    d = df.assign(cluster=labels, interruptions_last7=f["interruptions_last7"],
                  equipment_level=f["equipment_level"])
    prof = d.groupby("cluster").agg(
        days=("date", "count"), interruption_rate=("interruption_occurred", "mean"),
        avg_duration_hrs=("interruption_duration_hours", "mean"),
        avg_interruptions_last7=("interruptions_last7", "mean"),
        avg_equipment_level=("equipment_level", "mean")).reset_index()
    norm = lambda s: (s - s.min()) / (s.max() - s.min() + 1e-9)
    prof["_risk"] = (norm(prof.interruption_rate) + norm(prof.avg_duration_hrs)
                     + norm(prof.avg_interruptions_last7) + norm(prof.avg_equipment_level))
    order = prof["_risk"].rank(method="first").astype(int)
    names = {1: "Stable days"}
    names[len(prof)] = "High-disruption days"
    prof["profile"] = [names.get(o, "Moderate-disruption days") for o in order]
    prof = prof.drop(columns="_risk").sort_values("interruption_rate")
    return {"profile": prof, "labels": labels, "elbow": elbow, "sil": sil,
            "silhouette": float(silhouette_score(Xs, labels)),
            "latest_cluster": prof.set_index("cluster").loc[labels[-1], "profile"], "df": d}


# ----------------------------------------------------------------------------
# ANALYTICS HELPERS
# ----------------------------------------------------------------------------
def kpis(d):
    n, ints = len(d), int(d.interruption_occurred.sum())
    hrs = float(d.interruption_duration_hours.sum())
    return {"days": n, "int_days": ints, "hours": hrs,
            "rate": 100 * ints / n if n else 0.0,
            "avg": hrs / ints if ints else 0.0}


def cause_table(d):
    t = d[d.interruption_occurred == 1].groupby("reported_cause").agg(
        interruption_events=("date", "count"),
        total_hours=("interruption_duration_hours", "sum"),
        avg_hours=("interruption_duration_hours", "mean")).reset_index()
    if t.empty:
        return t
    t["score"] = 0.5 * t.interruption_events / t.interruption_events.sum() \
        + 0.5 * t.total_hours / max(t.total_hours.sum(), 1e-9)
    t = t.sort_values("score", ascending=False).reset_index(drop=True)
    t["priority"] = pd.cut(t["score"].rank(pct=True, method="first"), [0, .34, .67, 1.0],
                           labels=["Low", "Medium", "High"]).astype(str)
    t["score"] = t["score"].round(3)
    return t.round(2)


def insights(d, ml, cl):
    out = []
    k = kpis(d)
    if k["days"] == 0:
        return ["No records in the current filter."]
    out.append(f"**{k['int_days']} of {k['days']}** recorded days had an interruption "
               f"(**{k['rate']:.1f}%**), with **{k['hours']:.1f} total hours** and an average of "
               f"**{k['avg']:.2f} hours** per interruption.")
    ints = d[d.interruption_occurred == 1]
    if not ints.empty:
        m = ints.groupby("month").size()
        out.append(f"The month with the most interruptions is **{m.idxmax()}** ({m.max()} days).")
        w = ints.groupby("weekday", observed=True).size()
        out.append(f"**{w.idxmax()}** has the most interruption days ({w.max()}).")
        ct = ints[ints.reported_cause != "Not recorded"].groupby("reported_cause").size()
        if not ct.empty:
            out.append(f"The most frequent recorded cause is **{ct.idxmax()}** "
                       f"({ct.max()} events, {100 * ct.max() / len(ints):.0f}% of interruptions).")
        lg = ints.loc[ints.interruption_duration_hours.idxmax()]
        out.append(f"The longest interruption lasted **{lg.interruption_duration_hours:.2f} hours** "
                   f"on {lg.date:%Y-%m-%d} (cause: {lg.reported_cause}, area: {lg.affected_area}).")
        eq = d.groupby(d.equipment_status != "Normal").interruption_occurred.mean()
        if True in eq.index and False in eq.index:
            out.append(f"When equipment is **not Normal**, the interruption rate is "
                       f"**{100 * eq[True]:.0f}%** versus **{100 * eq[False]:.0f}%** when Normal.")
    if ml:
        b = ml["best_model"]; r = ml["results"].loc[b]
        out.append(f"Best next-day model on the chronological test set: **{b}** "
                   f"(Accuracy {r['Accuracy']:.2f}, Precision {r['Precision']:.2f}, "
                   f"Recall {r['Recall']:.2f}, F1 {r['F1-Score']:.2f}). Always predicting the majority "
                   f"class would score {ml['baseline_majority']:.2f} accuracy, and 'tomorrow = today' "
                   f"would score {ml['baseline_persistence']:.2f}.")
        if r["Recall"] < 0.5:
            out.append("⚠️ Recall is low: the model misses many real interruptions, so use its output "
                       "only as a supporting signal, not as the sole basis for decisions.")
        top = ml["models"]["Random Forest"]["importance"].sort_values(ascending=False).head(3)
        out.append("Most influential predictors (Random Forest): "
                   + ", ".join(f"**{i}**" for i in top.index) + ".")
        out.append(f"Estimated chance of an interruption after {ml['latest_date']:%Y-%m-%d}: "
                   f"**{100 * ml['models'][b]['tomorrow_proba']:.0f}%** → risk level **{ml['risk_level']}**.")
    if cl:
        hi = cl["profile"].iloc[-1]
        out.append(f"K-Means found {len(cl['profile'])} day-groups (silhouette {cl['silhouette']:.2f}); "
                   f"the highest-disruption group has {int(hi.days)} days, an interruption rate of "
                   f"{100 * hi.interruption_rate:.0f}% and an average duration of {hi.avg_duration_hrs:.1f} hrs.")
    return out


CAUSE_ACTIONS = {
    "Power interruption": "Coordinate with the electric cooperative on outage schedules and evaluate a backup power source for the pump.",
    "Pump/equipment issue": "Schedule preventive inspection of the pump and motor and keep critical spare parts on hand.",
    "Low water level": "Monitor the source water level daily and issue water-saving advisories during low-water months.",
    "Leakage": "Survey pipelines in the most affected zone and prioritize leak repair.",
    "Maintenance": "Schedule maintenance on low-demand days/hours and announce it to households in advance.",
    "Other": "Classify 'Other' events into specific causes so they can be addressed."}


def build_actions(d, ml, cl):
    acts = []
    if ml:
        p = 100 * ml["models"][ml["best_model"]]["tomorrow_proba"]
        ev = f"{ml['best_model']} estimates {p:.0f}% chance of an interruption after {ml['latest_date']:%Y-%m-%d}."
        if ml["risk_level"] == "High":
            acts.append(("High", "Place the repair crew on standby and notify households ahead of a likely interruption.", ev))
        elif ml["risk_level"] == "Medium":
            acts.append(("Medium", "Do a morning pre-check of the pump, power supply and water level.", ev))
        else:
            acts.append(("Low", "Continue routine daily monitoring.", ev))
    ints = d[d.interruption_occurred == 1]
    ct = cause_table(d)
    ct_known = ct[ct.reported_cause != "Not recorded"] if not ct.empty else ct
    if not ct_known.empty:
        top = ct_known.iloc[0]
        acts.append(("High", CAUSE_ACTIONS.get(top.reported_cause, "Investigate the top recurring cause."),
                     f"Top-priority cause: {top.reported_cause} ({int(top.interruption_events)} events, "
                     f"{top.total_hours:.1f} total hours)."))
    if not ints.empty:
        z = ints[ints.affected_area != "Not recorded"].groupby("affected_area").size()
        if not z.empty:
            acts.append(("Medium", f"Give extra inspection attention and advisories to {z.idxmax()}.",
                         f"{z.idxmax()} has the most interruption records ({z.max()})."))
        w = ints.groupby("weekday", observed=True).size()
        m = ints.groupby("month").size()
        acts.append(("Medium", f"Increase readiness on {w.idxmax()}s and during {m.idxmax()}.",
                     f"{w.idxmax()} has {w.max()} interruption days; {m.idxmax()} has {m.max()}."))
        p90 = ints.interruption_duration_hours.quantile(0.9)
        acts.append(("Medium", f"Set a response-time target so that interruptions do not exceed about {p90:.0f} hours.",
                     f"90% of interruptions last ≤ {p90:.1f} hrs; the longest is {ints.interruption_duration_hours.max():.1f} hrs."))
        nr = (ints.reported_cause == "Not recorded").mean()
        if nr > 0.10:
            acts.append(("Low", "Require the operator to record a cause for every interruption.",
                         f"{100 * nr:.0f}% of interruptions have no recorded cause."))
    last_eq = d["equipment_status"].iloc[-1] if len(d) else "Normal"
    if last_eq != "Normal":
        acts.append(("High", f"Inspect/repair equipment now (latest status: {last_eq}).",
                     "Interruption rate is higher on days when equipment is not Normal."))
    if cl:
        acts.append(("Low", f"Latest day belongs to the '{cl['latest_cluster']}' group; use the cluster profile to compare it with past days.",
                     f"K-Means silhouette = {cl['silhouette']:.2f}."))
    order = {"High": 0, "Medium": 1, "Low": 2}
    return sorted(acts, key=lambda a: order[a[0]])


def apply_filters(df):
    sb = st.sidebar
    sb.markdown("### Filters")
    lo, hi = df.date.min().date(), df.date.max().date()
    rng = sb.date_input("Date range", (lo, hi), min_value=lo, max_value=hi)
    causes = sorted(df.reported_cause.unique())
    cs = sb.multiselect("Reported cause", causes, default=causes)
    status = sb.multiselect("Interruption status", ["Interruption", "No interruption"],
                            default=["Interruption", "No interruption"])
    zones = sorted(df.affected_area.unique())
    zs = sb.multiselect("Affected area / zone", zones, default=zones)
    d = df
    if isinstance(rng, (tuple, list)) and len(rng) == 2:
        d = d[(d.date.dt.date >= rng[0]) & (d.date.dt.date <= rng[1])]
    d = d[d.reported_cause.isin(cs) & d.affected_area.isin(zs)]
    keep = []
    if "Interruption" in status:
        keep.append(1)
    if "No interruption" in status:
        keep.append(0)
    return d[d.interruption_occurred.isin(keep)]


def style(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=10))
    return fig


# ----------------------------------------------------------------------------
# MODULES
# ----------------------------------------------------------------------------
def kpi_row(d):
    k = kpis(d)
    c = st.columns(5)
    c[0].metric("Recorded days", k["days"])
    c[1].metric("Interruption days", k["int_days"])
    c[2].metric("Recorded interruption hours", f"{k['hours']:.1f}")
    c[3].metric("Interruption rate", f"{k['rate']:.1f}%")
    c[4].metric("Avg. hours / interruption", f"{k['avg']:.2f}")


def page_overview(d, ml):
    kpi_row(d)
    if ml:
        c1, c2 = st.columns([1, 2])
        c1.metric("Next-day interruption risk", ml["risk_level"],
                  f"{100 * ml['models'][ml['best_model']]['tomorrow_proba']:.0f}% chance")
        c2.info(f"Prediction is for the day after the last record ({ml['latest_date']:%Y-%m-%d}), "
                f"made by the best model on the test set: {ml['best_model']}.")
    wk = d.groupby("week").agg(interruption_days=("interruption_occurred", "sum")).reset_index()
    st.plotly_chart(style(px.line(wk, x="week", y="interruption_days", markers=True,
                                  title="Interruption days by week", color_discrete_sequence=[BLUE])))
    c1, c2 = st.columns(2)
    c1.plotly_chart(style(px.pie(d, names="water_availability_status", hole=.4,
                                 title="Water availability status")))
    ct = d[d.interruption_occurred == 1].groupby("reported_cause").size().reset_index(name="days")
    c2.plotly_chart(style(px.bar(ct.sort_values("days", ascending=False), x="reported_cause", y="days",
                                 title="Recorded causes", color_discrete_sequence=[BLUE])))
    st.caption("Use the sidebar to open each module and to filter the data.")


def page_exploration(d):
    kpi_row(d)
    st.subheader("Dataset overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", len(d)); c2.metric("Columns", d.shape[1] - 3)
    c3.metric("Date coverage", f"{d.date.min():%b %d, %Y} – {d.date.max():%b %d, %Y}")
    cols = [c for c in d.columns if c not in ("month", "weekday", "week")]
    st.dataframe(pd.DataFrame({"Column": cols, "Data type": [str(d[c].dtype) for c in cols],
                               "Non-null": [int(d[c].notna().sum()) for c in cols],
                               "Unique": [d[c].nunique() for c in cols]}), hide_index=True)
    st.subheader("Summary statistics")
    t1, t2 = st.tabs(["Numeric", "Categorical"])
    t1.dataframe(d[["interruption_occurred", "interruption_start_time", "interruption_end_time",
                    "interruption_duration_hours"]].describe().T.round(2))
    t2.dataframe(d[["water_availability_status", "reported_cause", "equipment_status",
                    "maintenance_activity", "affected_area"]].describe().T)
    st.subheader("Trends")
    daily = px.bar(d, x="date", y="interruption_duration_hours", title="Interruption hours per day",
                   color_discrete_sequence=[BLUE])
    st.plotly_chart(style(daily))
    mo = d.groupby("month").agg(interruption_days=("interruption_occurred", "sum"),
                                total_hours=("interruption_duration_hours", "sum")).reset_index()
    st.plotly_chart(style(px.bar(mo, x="month", y=["interruption_days", "total_hours"], barmode="group",
                                 title="Monthly interruptions and hours")))
    st.subheader("Distributions")
    c1, c2 = st.columns(2)
    ints = d[d.interruption_occurred == 1]
    c1.plotly_chart(style(px.histogram(ints, x="interruption_duration_hours", nbins=15,
                                       title="Distribution of interruption duration (hrs)",
                                       color_discrete_sequence=[BLUE])))
    wd = d.groupby("weekday", observed=True).interruption_occurred.sum().reset_index()
    c2.plotly_chart(style(px.bar(wd, x="weekday", y="interruption_occurred",
                                 title="Interruption days by weekday", color_discrete_sequence=[BLUE])))
    c3, c4 = st.columns(2)
    c3.plotly_chart(style(px.bar(d.equipment_status.value_counts().reset_index(), x="equipment_status",
                                 y="count", title="Equipment status", color_discrete_sequence=[BLUE])))
    c4.plotly_chart(style(px.bar(d.affected_area.value_counts().reset_index(), x="affected_area",
                                 y="count", title="Affected area / zone", color_discrete_sequence=[BLUE])))
    st.subheader("Missing-value analysis")
    base = ["date", "water_availability_status", "interruption_occurred", "interruption_start_time",
            "interruption_end_time", "interruption_duration_hours", "reported_cause",
            "equipment_status", "maintenance_activity", "affected_area"]
    ints_all = d[d.interruption_occurred == 1]
    mv = pd.DataFrame({"Column": base, "Missing": [int(d[c].isna().sum()) for c in base],
                       "Missing %": [round(100 * d[c].isna().mean(), 1) for c in base],
                       "Missing on interruption days": [int(ints_all[c].isna().sum()) for c in base]})
    mv["'Not recorded' on interruption days"] = [int((ints_all[c] == "Not recorded").sum())
                                                 if ints_all[c].dtype == object else 0 for c in base]
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(style(px.bar(mv, x="Column", y="Missing", title="Missing values per column",
                                 color_discrete_sequence=[BLUE])))
    c2.dataframe(mv, hide_index=True)
    st.caption("Start/end times are expected to be blank on days without an interruption. "
               "Blanks or 'Not recorded' on interruption days are real data-quality gaps.")
    with st.expander("Data preview"):
        st.dataframe(d.drop(columns=["month", "weekday", "week"]).head(50), hide_index=True)


def cm_fig(cm, title):
    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", x=["No", "Yes"], y=["No", "Yes"],
                    labels=dict(x="Predicted", y="Actual", color="Days"), title=title)
    return style(fig, 320)


def page_mining(full, ml):
    st.subheader("Classification: next-day interruption prediction")
    if not ml:
        st.warning("Not enough records (or only one class) for classification."); return
    st.caption(f"Target = actual interruption status of the following day. Chronological split: "
               f"train {ml['n_train']} days (until {ml['train_end']:%Y-%m-%d}), test {ml['n_test']} days "
               f"({ml['test_start']:%Y-%m-%d} – {ml['test_end']:%Y-%m-%d}). Models use the full dataset, "
               f"not the sidebar filters. Class-imbalance handled with balanced class weights.")
    name = st.selectbox("Select classification model", list(ml["models"]),
                        index=list(ml["models"]).index(ml["best_model"]))
    r = ml["models"][name]["metrics"]
    c = st.columns(4)
    for col, key in zip(c, ["Accuracy", "Precision", "Recall", "F1-Score"]):
        col.metric(key, f"{r[key]:.3f}")
    c1, c2 = st.columns(2)
    c1.plotly_chart(cm_fig(ml["models"][name]["cm"], f"Confusion matrix – {name}"))
    imp = ml["models"][name]["importance"]
    c2.plotly_chart(style(px.bar(imp, orientation="h", title="Feature importance",
                                 color_discrete_sequence=[BLUE]).update_layout(showlegend=False), 320))
    st.markdown("**Model comparison (test set)**")
    comp = ml["results"].round(3).copy()
    comp.loc["Baseline: majority class", "Accuracy"] = round(ml["baseline_majority"], 3)
    comp.loc["Baseline: tomorrow = today", "Accuracy"] = round(ml["baseline_persistence"], 3)
    st.dataframe(comp.astype(object).fillna("–").astype(str))
    st.caption("Tuned parameters (time-series CV on training data): "
               + "; ".join(f"{k}: {v}" for k, v in ml["params"].items()))
    if ml["test_positive_rate"] < 0.35:
        st.caption(f"Only {100 * ml['test_positive_rate']:.0f}% of test days are interruption days, so "
                   "accuracy alone is misleading. Compare Recall and F1-Score as well.")
    with st.expander("Decision Tree rules (interpretable)"):
        st.code(ml["tree_rules"])
    p = ml["models"][ml["best_model"]]["tomorrow_proba"]
    st.success(f"Prediction after {ml['latest_date']:%Y-%m-%d} ({ml['best_model']}): "
               f"**{100 * p:.0f}% chance of interruption → {ml['risk_level']} risk**")
    st.divider()
    st.subheader("Clustering: K-Means")
    k = st.slider("Number of clusters (k)", 2, 6, 3)
    cl = run_clustering(full, k)
    if not cl:
        st.warning("Not enough varied records for clustering."); return
    c1, c2, c3 = st.columns([1, 2, 2])
    c1.metric("Silhouette score", f"{cl['silhouette']:.3f}")
    c2.plotly_chart(style(px.line(cl["elbow"], x="k", y="inertia", markers=True,
                                  title="Elbow method", color_discrete_sequence=[BLUE]), 280))
    c3.plotly_chart(style(px.line(cl["sil"], x="k", y="silhouette", markers=True,
                                  title="Silhouette by k", color_discrete_sequence=[BLUE]), 280))
    d = cl["df"].copy(); d["cluster_profile"] = d.cluster.map(cl["profile"].set_index("cluster").profile)
    fig = px.scatter(d, x="date", y="interruption_duration_hours", color="cluster_profile",
                     title="Days colored by cluster", hover_data=["reported_cause", "equipment_status"])
    st.plotly_chart(style(fig))
    st.dataframe(cl["profile"].round(2), hide_index=True)


def page_visual(d):
    st.subheader("Interactive charts, comparisons, and drill-down")
    c1, c2, c3 = st.columns(3)
    by = c1.selectbox("Compare results by", ["reported_cause", "affected_area", "equipment_status",
                                              "maintenance_activity", "weekday", "month"])
    meas = c2.selectbox("Measure to compare", ["Interruption days", "Total hours", "Average hours"])
    grain = c3.radio("Trend grain", ["Daily", "Weekly", "Monthly"], horizontal=True)
    ints = d[d.interruption_occurred == 1]
    g = ints.groupby(by, observed=True).agg(**{"Interruption days": ("date", "count"),
                                               "Total hours": ("interruption_duration_hours", "sum"),
                                               "Average hours": ("interruption_duration_hours", "mean")}).reset_index()
    if g.empty:
        st.warning("No interruption records in the current filter."); return
    st.plotly_chart(style(px.bar(g.sort_values(meas, ascending=False), x=by, y=meas,
                                 title=f"{meas} by {by}", color_discrete_sequence=[BLUE])))
    key = {"Daily": "date", "Weekly": "week", "Monthly": "month"}[grain]
    tr = d.groupby(key).agg(interruption_days=("interruption_occurred", "sum"),
                            hours=("interruption_duration_hours", "sum")).reset_index()
    st.plotly_chart(style(px.line(tr, x=key, y=["interruption_days", "hours"], markers=True,
                                  title=f"{grain} trend")))
    hm = ints.groupby(["month", "weekday"], observed=True).size().reset_index(name="days")
    st.plotly_chart(style(px.density_heatmap(hm, x="weekday", y="month", z="days", color_continuous_scale="Blues",
                                             category_orders={"weekday": WEEKDAYS}, title="Heatmap: month × weekday")))
    st.markdown("#### Drill-down")
    opts = sorted(ints[by].astype(str).unique())
    pick = st.selectbox(f"Select a {by} to inspect", opts)
    sub = ints[ints[by].astype(str) == pick].drop(columns=["month", "weekday", "week"])
    st.write(f"Showing **{len(sub)}** records for **{pick}**")
    st.dataframe(sub, hide_index=True)
    st.download_button("Download drill-down records (CSV)", sub.to_csv(index=False).encode(),
                       "drilldown_records.csv", "text/csv")


def page_insights(d, ml, cl):
    st.subheader("Data-based observations")
    for line in insights(d, ml, cl):
        st.markdown(f"- {line}")
    if cl:
        st.subheader("What the day-groups mean")
        for _, r in cl["profile"].iterrows():
            st.markdown(f"- **{r.profile}** ({int(r.days)} days): interruption rate {100 * r.interruption_rate:.0f}%, "
                        f"avg duration {r.avg_duration_hrs:.1f} hrs, avg interruptions in prior 7 days {r.avg_interruptions_last7:.1f}.")
    st.caption("These are patterns found in the records. They show association, not proof of cause.")


def page_decision(d, ml, cl):
    st.subheader("Recommended interventions and management actions")
    if ml:
        c = st.columns(3)
        c[0].metric("Next-day risk", ml["risk_level"])
        ct = cause_table(d)
        if not ct.empty:
            c[1].metric("Priority cause", ct.iloc[0].reported_cause)
            c[2].metric("Avg duration of priority cause", f"{ct.iloc[0].avg_hours:.2f} hrs")
    acts = build_actions(d, ml, cl)
    st.dataframe(pd.DataFrame(acts, columns=["Priority", "Recommended action", "Supporting evidence"]),
                 hide_index=True)
    st.subheader("Priority indicators by cause")
    ct = cause_table(d)
    if ct.empty:
        st.info("No interruption records in the current filter.")
    else:
        st.dataframe(ct.rename(columns={"score": "priority_score"}), hide_index=True)
        st.plotly_chart(style(px.bar(ct.rename(columns={"score": "priority_score"}), x="reported_cause", y="priority_score", color="priority",
                                     color_discrete_map={"High": "#D62728", "Medium": "#FF9900", "Low": BLUE},
                                     title="Priority score (50% frequency + 50% total hours)")))
    st.caption("Recommendations are generated from the filtered records and the model outputs. "
               "Validate with water-system personnel before acting.")


def build_report_html(d, ml, cl):
    k = kpis(d)
    acts = pd.DataFrame(build_actions(d, ml, cl), columns=["Priority", "Recommended action", "Supporting evidence"])
    ct = cause_table(d)
    li = "".join(f"<li>{x.replace('**', '')}</li>" for x in insights(d, ml, cl))
    res = ml["results"].round(3).to_html() if ml else "<p>Not available.</p>"
    trend = d.groupby("week").agg(interruption_days=("interruption_occurred", "sum")).reset_index()
    chart = px.line(trend, x="week", y="interruption_days", markers=True,
                    title="Interruption days by week").to_html(full_html=False, include_plotlyjs="cdn")
    return f"""<html><head><meta charset='utf-8'><title>Water Supply Interruption Report</title>
<style>body{{font-family:Arial;margin:30px;max-width:1000px}}table{{border-collapse:collapse}}
td,th{{border:1px solid #ccc;padding:5px 8px;font-size:13px}}th{{background:#e8f1fb}}</style></head><body>
<h1>Water Supply Interruption Analytical Report</h1>
<p>Barangay San Andres, Bunawan, Agusan del Sur<br>Period: {d.date.min():%Y-%m-%d} to {d.date.max():%Y-%m-%d}
 | Generated: {pd.Timestamp.now():%Y-%m-%d %H:%M}</p>
<h2>Summary</h2><p>Recorded days: <b>{k['days']}</b> | Interruption days: <b>{k['int_days']}</b> |
Total hours: <b>{k['hours']:.1f}</b> | Interruption rate: <b>{k['rate']:.1f}%</b></p>
<h2>Key findings</h2><ul>{li}</ul>
<h2>Classification results (test set)</h2>{res}
<h2>Priority indicators by cause</h2>{ct.to_html(index=False) if not ct.empty else '<p>None</p>'}
<h2>Recommended management actions</h2>{acts.to_html(index=False)}
<h2>Trend</h2>{chart}
<p><i>Academic prototype. Verify data quality, permissions and model performance before operational use.</i></p>
</body></html>"""


def page_reporting(d, ml, cl):
    st.subheader("Downloadable analytical report")
    html = build_report_html(d, ml, cl)
    c = st.columns(3)
    c[0].download_button("⬇ Analytical report (HTML)", html.encode(), "water_interruption_report.html", "text/html")
    c[1].download_button("⬇ Filtered records (CSV)",
                         d.drop(columns=["month", "weekday", "week"]).to_csv(index=False).encode(),
                         "filtered_records.csv", "text/csv")
    if ml:
        pr = ml["models"][ml["best_model"]]["predictions"]
        c[2].download_button("⬇ Test-set predictions (CSV)", pr.to_csv(index=False).encode(),
                             "next_day_predictions.csv", "text/csv")
    st.caption("Open the HTML report in a browser and use Print → Save as PDF for a PDF copy.")
    st.markdown("**Summary preview**")
    for line in insights(d, ml, cl):
        st.markdown(f"- {line}")
    st.dataframe(pd.DataFrame(build_actions(d, ml, cl),
                              columns=["Priority", "Recommended action", "Supporting evidence"]), hide_index=True)


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    sb = st.sidebar
    sb.title("Dashboard Navigation")
    module = sb.radio("Select module", MODULES)
    sb.divider()
    up = sb.file_uploader("Upload water-system CSV", type="csv")
    sb.caption("Required columns: date, interruption_occurred (Yes/No or 1/0). Other columns are optional.")
    try:
        if up is not None:
            full = load_csv(up)
        elif SAMPLE_PATH.exists():
            full = load_csv(SAMPLE_PATH)
            sb.warning("Using the bundled SAMPLE dataset (synthetic, for prototype testing only).")
        else:
            st.info("Upload a CSV to begin."); return
    except Exception as e:
        st.error(f"Could not read the dataset: {e}"); return
    if full.empty:
        st.error("The dataset has no valid rows."); return

    d = apply_filters(full)
    st.title("💧 Water Supply Interruption Analytics Dashboard")
    st.caption("Barangay San Andres, Bunawan, Agusan del Sur · Data Mining-Driven Decision Support")
    if d.empty:
        st.warning("No records match the current filters."); return

    ml = run_classification(full)
    cl = run_clustering(full, 3)
    if module == "Overview": page_overview(d, ml)
    elif module.startswith("1"): page_exploration(d)
    elif module.startswith("2"): page_mining(full, ml)
    elif module.startswith("3"): page_visual(d)
    elif module.startswith("4"): page_insights(d, ml, cl)
    elif module.startswith("5"): page_decision(d, ml, cl)
    else: page_reporting(d, ml, cl)
    st.divider()
    st.caption("Academic prototype. Verify data quality, permissions, and model performance before operational use.")


main()
