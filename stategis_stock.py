# strategic_stock_health_index.py
# Streamlit app: Strategic Stock Health Index (Inventory)
# - Upload your inventory CSV or use demo data
# - Computes a composite "Stock Health Index" (0-100)
# - Adjustable weights for turnover, margin, cover alignment, age freshness, and stockout risk
# - Navy & Gold styling

import math
import io
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st

# --------------------------- THEME / STYLES ---------------------------
NAVY = "#001f3f"   # dark navy
GOLD = "#C9A227"   # dark gold

st.set_page_config(
    page_title="Strategic Stock Health Index",
    page_icon="🧭",
    layout="wide"
)

st.markdown(
    f"""
    <style>
      .block-container {{
        padding-top: 1rem; padding-bottom: 2rem; max-width: 1400px;
      }}
      .ra-header {{
        background: linear-gradient(90deg, {NAVY}, #0e2a57);
        color: white; padding: 18px 20px; border-radius: 14px; 
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 6px 20px rgba(0,0,0,0.25);
      }}
      .ra-chip {{
        display: inline-block; padding: 4px 10px; border-radius: 999px;
        background: rgba(201,162,39,0.15); color: {GOLD}; font-weight: 600; font-size: 12px;
        border: 1px solid rgba(201,162,39,0.35); margin-left: 8px;
      }}
      .metric-card {{
        background: #0f1b31; border: 1px solid rgba(201,162,39,0.25); 
        border-radius: 16px; padding: 14px 16px; color: #e9eef7;
      }}
      .section-title {{
        color: #e9eef7; font-weight: 700; font-size: 1.05rem; margin: 6px 0 8px;
      }}
      .caption {{ color: #b6c1d4; font-size: 0.85rem; }}
      .gold {{ color: {GOLD}; }}
      .stDownloadButton > button {{ border-radius: 999px; border: 1px solid {GOLD} !important; }}
      .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; border:1px solid rgba(201,162,39,0.45); color:{GOLD}; }}
    </style>
    """,
    unsafe_allow_html=True
)

# --------------------------- DEMO DATA ---------------------------
def demo_inventory(n=120, seed=42):
    rng = np.random.default_rng(seed)
    today = pd.Timestamp.today().normalize()
    cats = rng.choice(["Fasteners","Paint","Electrical","Plumbing","Tools"], size=n, p=[0.2,0.2,0.2,0.2,0.2])
    xyz = rng.choice(["X","Y","Z"], size=n, p=[0.35,0.4,0.25])
    abc = rng.choice(["A","B","C"], size=n, p=[0.2,0.5,0.3])
    lead = rng.integers(3, 30, size=n)
    target_cover = rng.integers(15, 60, size=n)
    unit_cost = rng.uniform(10, 800, size=n).round(2)
    gm = rng.uniform(0.15, 0.45, size=n)
    price = (unit_cost / (1 - gm)).round(2)
    avg_daily_sales = rng.gamma(shape=1.4, scale=0.9, size=n)  # skewed demand
    demand_cv = rng.uniform(0.2, 1.2, size=n)
    on_hand = np.clip((avg_daily_sales * rng.uniform(10, 90, size=n) * (1 + demand_cv)).astype(int), 0, None)
    last_sale_days = rng.integers(0, 120, size=n)
    first_sale_days = rng.integers(200, 1200, size=n)
    stockout_days = rng.integers(0, 20, size=n)

    df = pd.DataFrame({
        "sku": [f"SKU{1000+i}" for i in range(n)],
        "product": [f"Item {i}" for i in range(n)],
        "category": cats,
        "abc_class": abc,
        "xyz_class": xyz,
        "unit_cost": unit_cost,
        "sell_price": price,
        "gross_margin_pct": gm,
        "avg_daily_sales": avg_daily_sales,
        "demand_cv": demand_cv,
        "on_hand_qty": on_hand,
        "supplier_lead_time_days": lead,
        "target_cover_days": target_cover,
        "last_sale_date": [today - pd.Timedelta(int(d), "D") for d in last_sale_days],
        "first_sale_date": [today - pd.Timedelta(int(d), "D") for d in first_sale_days],
        "stockout_days_90d": stockout_days,
    })
    # Derived
    df["cogs_daily"] = df["avg_daily_sales"] * df["unit_cost"]
    df["on_hand_days_cover"] = np.where(df["avg_daily_sales"]>0, df["on_hand_qty"]/df["avg_daily_sales"], np.nan)
    df["stock_turns_annual"] = np.where(df["on_hand_qty"]>0, (df["avg_daily_sales"]*365)/np.maximum(df["on_hand_qty"],1), np.nan)
    df["age_days"] = (today - df["first_sale_date"]).dt.days
    return df

TEMPLATE_COLUMNS = [
    "sku","product","category","abc_class","xyz_class","unit_cost","sell_price",
    "gross_margin_pct","avg_daily_sales","demand_cv","on_hand_qty",
    "supplier_lead_time_days","target_cover_days","last_sale_date","first_sale_date",
    "stockout_days_90d"
]

def template_df():
    today = pd.Timestamp.today().normalize().date().isoformat()
    earlier = (pd.Timestamp.today().normalize() - pd.Timedelta(400,"D")).date().isoformat()
    return pd.DataFrame([{
        "sku":"SKU1001","product":"Widget A","category":"Tools","abc_class":"A","xyz_class":"X",
        "unit_cost":120.0,"sell_price":200.0,"gross_margin_pct":0.40,"avg_daily_sales":3.2,"demand_cv":0.45,
        "on_hand_qty":220,"supplier_lead_time_days":14,"target_cover_days":35,
        "last_sale_date":today,"first_sale_date":earlier,"stockout_days_90d":2
    }])[TEMPLATE_COLUMNS]

# --------------------------- HELPERS ---------------------------
def minmax(series, invert=False):
    s = series.astype(float).replace([np.inf, -np.inf], np.nan)
    lo, hi = s.min(skipna=True), s.max(skipna=True)
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        out = pd.Series(50.0, index=series.index)  # neutral when no range
    else:
        out = (s - lo) / (hi - lo) * 100.0
    if invert:
        out = 100.0 - out
    return out.clip(0, 100)

def cover_alignment_score(on_hand_days, target_days):
    # score penalizes deviation from target, symmetric around 0 gap
    gap = (on_hand_days - target_days).abs()
    # Convert gap to score: 0 gap -> 100; 60+ days off -> ~0
    score = (100.0 * np.exp(-gap/30.0)).clip(0, 100)
    return score

def stockout_risk_score(lead_time, demand_cv, on_hand_days):
    # Heuristic risk: higher lead time & variability with low cover => high risk
    # Convert to a 0-100 "risk" then invert to a "goodness" score
    lt = pd.to_numeric(lead_time, errors="coerce").fillna(0).clip(lower=0)
    cv = pd.to_numeric(demand_cv, errors="coerce").fillna(0).clip(lower=0)
    cover = pd.to_numeric(on_hand_days, errors="coerce")
    cover = cover.where(cover.notna(), 0).clip(lower=0)
    raw_risk = (lt/30.0)*0.5 + (cv/1.0)*0.5 - (cover/60.0)*0.4  # mix, negative for more cover
    # Normalize to 0..100
    risk = minmax(raw_risk, invert=False)
    goodness = 100.0 - risk
    return goodness

def compute_health(df, w_turn=0.25, w_margin=0.25, w_cover=0.25, w_age=0.15, w_stockout=0.10):
    out = df.copy()

    # Derived fields if missing
    if "on_hand_days_cover" not in out.columns:
        out["on_hand_days_cover"] = np.where(out["avg_daily_sales"]>0, out["on_hand_qty"]/out["avg_daily_sales"], np.nan)
    if "stock_turns_annual" not in out.columns:
        out["stock_turns_annual"] = np.where(out["on_hand_qty"]>0, (out["avg_daily_sales"]*365)/np.maximum(out["on_hand_qty"],1), np.nan)
    if "gross_margin_pct" not in out.columns:
        out["gross_margin_pct"] = np.where((out.get("sell_price") is not None) & (out.get("unit_cost") is not None),
                                           1 - (out["unit_cost"]/out["sell_price"]).replace([np.inf,-np.inf], np.nan),
                                           np.nan)

    # Scores 0..100
    out["score_turnover"] = minmax(out["stock_turns_annual"], invert=False)
    out["score_margin"]   = minmax(out["gross_margin_pct"], invert=False)
    out["score_cover"]    = cover_alignment_score(out["on_hand_days_cover"], out["target_cover_days"])
    # Age: fresher is better -> invert age (scaled)
    out["age_days"] = out.get("age_days", (pd.Timestamp.today().normalize() - pd.to_datetime(out["first_sale_date"])).dt.days)
    out["score_age"]      = minmax(out["age_days"], invert=True)
    out["score_stockout"] = stockout_risk_score(out["supplier_lead_time_days"], out["demand_cv"], out["on_hand_days_cover"])

    # Clamp weights
    total_w = w_turn + w_margin + w_cover + w_age + w_stockout
    if total_w <= 0:
        total_w = 1.0
    w_turn, w_margin, w_cover, w_age, w_stockout = [w/total_w for w in (w_turn,w_margin,w_cover,w_age,w_stockout)]

    out["health_index"] = (
        w_turn * out["score_turnover"] +
        w_margin * out["score_margin"]   +
        w_cover * out["score_cover"]     +
        w_age * out["score_age"]         +
        w_stockout * out["score_stockout"]
    ).clip(0, 100)

    # Bands
    bins = [-0.1, 40, 60, 100.1]
    labels = ["At Risk","Stable","Strong"]
    out["health_band"] = pd.cut(out["health_index"], bins=bins, labels=labels, include_lowest=True)

    return out

def download_button_csv(df, filename, label):
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(label=label, data=csv, file_name=filename, mime="text/csv")

# --------------------------- SIDEBAR ---------------------------
with st.sidebar:
    st.markdown(f"<h3 style='color:{GOLD}'>Data & Weights</h3>", unsafe_allow_html=True)
    source = st.radio("Data source", ["Use demo data", "Upload CSV"], index=0)
    uploaded = None
    if source == "Upload CSV":
        uploaded = st.file_uploader("Upload inventory CSV", type=["csv"])
        st.caption("Columns suggested: sku, product, category, abc_class, xyz_class, unit_cost, sell_price, gross_margin_pct, avg_daily_sales, demand_cv, on_hand_qty, supplier_lead_time_days, target_cover_days, last_sale_date, first_sale_date, stockout_days_90d")
    st.markdown("---")

    st.caption("Weights (sum auto-normalized):")
    w_turn = st.slider("Turnover", 0.0, 1.0, 0.25, 0.05)
    w_margin = st.slider("Margin", 0.0, 1.0, 0.25, 0.05)
    w_cover = st.slider("Cover alignment", 0.0, 1.0, 0.25, 0.05)
    w_age = st.slider("Age freshness", 0.0, 1.0, 0.15, 0.05)
    w_stockout = st.slider("Stockout risk (goodness)", 0.0, 1.0, 0.10, 0.05)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        download_button_csv(template_df(), "inventory_template.csv", "Download CSV template")
    with c2:
        download_button_csv(demo_inventory(20), "demo_inventory_sample.csv", "Download 20-row demo sample")

# --------------------------- HEADER ---------------------------
st.markdown(
    f"""
    <div class="ra-header">
      <div style="display:flex; align-items:center; justify-content:space-between;">
        <div>
          <div style="font-size: 1.6rem; font-weight:800;">Strategic Stock Health Index</div>
          <div style="opacity:0.9; margin-top:4px;">Inventory triage that balances turnover, margin, cover, freshness, and stockout risk</div>
        </div>
        <div class="ra-chip">Navy &amp; Gold</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True
)
st.write("")

# --------------------------- LOAD DATA ---------------------------
if source == "Use demo data":
    df_raw = demo_inventory()
    data_label = "Demo data (synthetic)"
else:
    if uploaded is None:
        st.warning("Upload a CSV or switch to Demo data.")
        st.stop()
    try:
        df_raw = pd.read_csv(uploaded)
        missing = [c for c in ["sku","product","on_hand_qty","avg_daily_sales","target_cover_days","supplier_lead_time_days"] if c not in df_raw.columns]
        if missing:
            st.info("Missing columns will be inferred when possible. Required minimum: sku, product, on_hand_qty, avg_daily_sales, target_cover_days, supplier_lead_time_days.")
        data_label = f"Uploaded CSV: {uploaded.name}"
    except Exception as e:
        st.error(f"CSV error: {e}")
        st.stop()

# --------------------------- COMPUTE ---------------------------
df = compute_health(df_raw, w_turn, w_margin, w_cover, w_age, w_stockout)

# --------------------------- OVERVIEW ---------------------------
top_l, top_r = st.columns([1.4, 1])

with top_l:
    st.markdown(f"<div class='section-title'>Inventory Table <span class='gold'>({data_label})</span></div>", unsafe_allow_html=True)
    show_cols = ["sku","product","category","abc_class","xyz_class","on_hand_qty","avg_daily_sales","on_hand_days_cover","target_cover_days","stock_turns_annual","gross_margin_pct","health_index","health_band"]
    show_cols = [c for c in show_cols if c in df.columns]
    st.dataframe(df[show_cols].round(3), use_container_width=True, height=380)

with top_r:
    st.markdown(f"<div class='section-title'>Health Bands</div>", unsafe_allow_html=True)
    band_counts = df["health_band"].value_counts(dropna=False).reindex(["Strong","Stable","At Risk"]).fillna(0).astype(int)
    band_df = pd.DataFrame({"band": band_counts.index.astype(str), "count": band_counts.values})
    try:
        import altair as alt
        bar = alt.Chart(band_df).mark_bar().encode(
            x=alt.X("band:N", title="Band"),
            y=alt.Y("count:Q", title="Count"),
            tooltip=["band","count"]
        ).properties(height=220)
        st.altair_chart(bar, use_container_width=True)
    except Exception:
        st.write(band_df)

    st.markdown(f"<div class='section-title'>Key Metrics</div>", unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    n = len(df)
    strong = int((df["health_band"]=="Strong").sum())
    stable = int((df["health_band"]=="Stable").sum())
    risk = int((df["health_band"]=="At Risk").sum())
    with m1:
        st.markdown(f"<div class='metric-card'>Strong<br><b>{strong}</b> / {n}</div>", unsafe_allow_html=True)
    with m2:
        st.markdown(f"<div class='metric-card'>Stable<br><b>{stable}</b> / {n}</div>", unsafe_allow_html=True)
    with m3:
        st.markdown(f"<div class='metric-card'>At Risk<br><b>{risk}</b> / {n}</div>", unsafe_allow_html=True)

st.markdown("---")

# --------------------------- VIEWS ---------------------------
st.markdown(f"<div class='section-title'>Diagnostics</div>", unsafe_allow_html=True)
tab1, tab2, tab3 = st.tabs(["Cover vs Target", "Turnover vs Margin", "Age vs Health"])

try:
    import altair as alt
    with tab1:
        if {"on_hand_days_cover","target_cover_days","health_index"}.issubset(df.columns):
            chart_df = df.copy()
            chart_df["gap"] = chart_df["on_hand_days_cover"] - chart_df["target_cover_days"]
            c = alt.Chart(chart_df).mark_circle(size=80).encode(
                x=alt.X("on_hand_days_cover:Q", title="On-hand Cover (days)"),
                y=alt.Y("target_cover_days:Q", title="Target Cover (days)"),
                tooltip=["sku","product","on_hand_days_cover","target_cover_days","health_index"]
            ).properties(height=350)
            st.altair_chart(c, use_container_width=True)
        else:
            st.info("Required columns missing for this chart.")
    with tab2:
        if {"stock_turns_annual","gross_margin_pct","health_index"}.issubset(df.columns):
            c = alt.Chart(df).mark_circle(size=80).encode(
                x=alt.X("stock_turns_annual:Q", title="Stock Turns (annual)"),
                y=alt.Y("gross_margin_pct:Q", title="Gross Margin %"),
                tooltip=["sku","product","stock_turns_annual","gross_margin_pct","health_index"]
            ).properties(height=350)
            st.altair_chart(c, use_container_width=True)
        else:
            st.info("Required columns missing for this chart.")
    with tab3:
        if {"age_days","health_index"}.issubset(df.columns):
            c = alt.Chart(df).mark_circle(size=80).encode(
                x=alt.X("age_days:Q", title="Age (days)"),
                y=alt.Y("health_index:Q", title="Health Index"),
                tooltip=["sku","product","age_days","health_index"]
            ).properties(height=350)
            st.altair_chart(c, use_container_width=True)
        else:
            st.info("Required columns missing for this chart.")
except Exception:
    st.info("Install altair for interactive charts: pip install altair")

st.markdown("---")

# --------------------------- ACTIONS ---------------------------
st.markdown(f"<div class='section-title'>Exports</div>", unsafe_allow_html=True)
c1, c2 = st.columns(2)
with c1:
    download_button_csv(df, "stock_health_index_results.csv", "Download results CSV")
with c2:
    keep_cols = ["sku","product","health_index","health_band","score_turnover","score_margin","score_cover","score_age","score_stockout"]
    keep_cols = [c for c in keep_cols if c in df.columns]
    download_button_csv(df[keep_cols], "triage_shortlist.csv", "Download triage shortlist")

# --------------------------- FOOTER ---------------------------
st.markdown(
    "<div style='text-align:center; opacity:0.85; font-size:0.85rem; margin-top:10px;'>"
    "This tool supports decision-making and does not replace professional judgment."
    "</div>",
    unsafe_allow_html=True
)
