"""Streamlit dashboard for buyer segmentation and investment profiling."""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402

st.set_page_config(
    page_title="Parcl Buyer Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Names used by Plotly for country and US state maps
COUNTRY_NAMES = {"USA": "United States", "UK": "United Kingdom"}
US_STATES = {
    "Arizona": "AZ", "California": "CA", "Colorado": "CO", "Florida": "FL",
    "Georgia": "GA", "Kansas": "KS", "Nevada": "NV", "New York": "NY",
    "Ohio": "OH", "Oregon": "OR", "Texas": "TX", "Utah": "UT",
    "Virginia": "VA", "Washington": "WA", "Wyoming": "WY",
}
PALETTE = ["#1f4e79", "#e07b39", "#2a9d8f", "#8e5ea2", "#c44e52", "#7f7f7f"]

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem;}
    div[data-testid="stMetric"] {
        background: #f3f6fa; border: 1px solid #dde5ee;
        border-radius: 8px; padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading data")
def load_data():
    """Load segmented clients; run the training pipeline if outputs are missing."""
    if not config.SEGMENTED_FILE.exists():
        from src import train
        train.main()
    df = pd.read_csv(config.SEGMENTED_FILE)
    profiles = pd.read_csv(config.PROFILE_FILE)
    metrics = json.loads(config.METRICS_FILE.read_text())
    k_table = pd.read_csv(config.PROCESSED_DIR / "k_selection.csv")
    return df, profiles, metrics, k_table


df_all, profiles, metrics, k_table = load_data()
segments = list(df_all.groupby("segment")["cluster"].first().sort_values().index)
color_map = {seg: PALETTE[i % len(PALETTE)] for i, seg in enumerate(segments)}


def money(value: float) -> str:
    """Format a dollar value in millions or thousands."""
    return f"${value / 1e6:.2f}M" if value >= 1e6 else f"${value / 1e3:.0f}K"


def style(fig, height: int = 380):
    """Apply a common layout to Plotly figures."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        legend_title_text="",
        font=dict(size=13),
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar: navigation and filters
# ---------------------------------------------------------------------------
st.sidebar.title("Parcl Buyer Intelligence")
page = st.sidebar.radio(
    "Section",
    [
        "Buyer Segmentation Overview",
        "Investor Behavior Dashboard",
        "Geographic Buyer Analysis",
        "Segment Insights Panel",
    ],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Filters")

countries = st.sidebar.multiselect(
    "Country", sorted(df_all["country"].unique()), placeholder="All countries"
)
region_pool = df_all[df_all["country"].isin(countries)] if countries else df_all
regions = st.sidebar.multiselect(
    "Region", sorted(region_pool["region"].unique()), placeholder="All regions"
)
purposes = st.sidebar.multiselect(
    "Acquisition purpose", sorted(df_all["acquisition_purpose"].unique()),
    placeholder="All purposes",
)
client_types = st.sidebar.multiselect(
    "Client type", sorted(df_all["client_type"].unique()), placeholder="All types"
)

df = df_all.copy()
if countries:
    df = df[df["country"].isin(countries)]
if regions:
    df = df[df["region"].isin(regions)]
if purposes:
    df = df[df["acquisition_purpose"].isin(purposes)]
if client_types:
    df = df[df["client_type"].isin(client_types)]

st.sidebar.caption(f"{len(df):,} of {len(df_all):,} clients match the filters")

st.title(page)

if df.empty:
    st.warning("No clients match the selected filters. Adjust the filters in the sidebar.")
    st.stop()


# ---------------------------------------------------------------------------
# Page 1: overview
# ---------------------------------------------------------------------------
def overview():
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clients", f"{len(df):,}")
    c2.metric("Segments", df["segment"].nunique())
    c3.metric("Average spend per client", money(df["total_spend"].mean()))
    c4.metric("Average satisfaction", f"{df['satisfaction_score'].mean():.2f} / 5")

    counts = df["segment"].value_counts().reindex(segments).dropna().reset_index()
    counts.columns = ["segment", "clients"]

    left, right = st.columns(2)
    fig = px.pie(
        counts, names="segment", values="clients", hole=0.55,
        color="segment", color_discrete_map=color_map,
        title="Share of clients by segment",
    )
    fig.update_traces(textinfo="percent+label", textposition="outside")
    left.plotly_chart(style(fig), width="stretch")

    fig = px.bar(
        counts, x="segment", y="clients", color="segment", text="clients",
        color_discrete_map=color_map, title="Clients per segment",
    )
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Clients")
    right.plotly_chart(style(fig), width="stretch")

    sample = df.sample(min(len(df), 1500), random_state=config.RANDOM_STATE)
    fig = px.scatter(
        sample, x="pca_1", y="pca_2", color="segment",
        color_discrete_map=color_map, opacity=0.7,
        hover_data=["client_id", "country", "acquisition_purpose"],
        title="Client map: first two principal components",
        labels={"pca_1": "Component 1", "pca_2": "Component 2"},
    )
    st.plotly_chart(style(fig, 460), width="stretch")

    with st.expander("Model quality and cluster selection"):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Silhouette (K-Means)", f"{metrics['silhouette_kmeans']:.3f}")
        m2.metric("Silhouette (Hierarchical)", f"{metrics['silhouette_hierarchical']:.3f}")
        m3.metric("Davies-Bouldin", f"{metrics['davies_bouldin']:.2f}")
        m4.metric("K-Means vs Hierarchical (ARI)", f"{metrics['ari_kmeans_vs_hierarchical']:.2f}")

        a, b = st.columns(2)
        fig = px.line(k_table, x="k", y="inertia", markers=True, title="Elbow method")
        fig.add_vline(x=metrics["n_clusters"], line_dash="dash", line_color="#c44e52")
        a.plotly_chart(style(fig, 320), width="stretch")
        fig = go.Figure()
        fig.add_scatter(x=k_table["k"], y=k_table["silhouette_kmeans"], mode="lines+markers", name="K-Means")
        fig.add_scatter(x=k_table["k"], y=k_table["silhouette_hierarchical"], mode="lines+markers", name="Hierarchical")
        fig.update_layout(title="Silhouette score by number of clusters", xaxis_title="k")
        b.plotly_chart(style(fig, 320), width="stretch")
        st.caption(
            "Silhouette values are low and nearly flat across k, which means buyer groups "
            "overlap and should be read as behavioural tendencies, not sharp boundaries."
        )


# ---------------------------------------------------------------------------
# Page 2: investor behaviour
# ---------------------------------------------------------------------------
def behavior():
    agg = df.groupby("segment").agg(
        clients=("client_id", "count"),
        investment_pct=("acquisition_purpose", lambda s: (s == "Investment").mean() * 100),
        loan_pct=("loan_applied", lambda s: (s == "Yes").mean() * 100),
        avg_units=("n_units", "mean"),
        avg_spend=("total_spend", "mean"),
        avg_unit_price=("avg_price", "mean"),
        office_pct=("office_share", lambda s: s.mean() * 100),
        satisfaction=("satisfaction_score", "mean"),
    ).reindex(segments).dropna().reset_index()

    c1, c2 = st.columns(2)
    purpose = (
        df.groupby(["segment", "acquisition_purpose"]).size()
        .groupby(level=0).transform(lambda s: s / s.sum() * 100)
        .reset_index(name="pct")
    )
    fig = px.bar(
        purpose, x="segment", y="pct", color="acquisition_purpose", barmode="stack",
        title="Acquisition purpose mix by segment (%)",
        color_discrete_sequence=["#1f4e79", "#e07b39"],
    )
    fig.update_layout(xaxis_title="", yaxis_title="% of clients")
    c1.plotly_chart(style(fig), width="stretch")

    fig = px.bar(
        agg, x="segment", y="avg_spend", color="segment", color_discrete_map=color_map,
        title="Average total spend per client", text=agg["avg_spend"].map(money),
    )
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="USD")
    c2.plotly_chart(style(fig), width="stretch")

    c3, c4 = st.columns(2)
    fig = px.bar(
        agg, x="segment", y="avg_units", color="segment", color_discrete_map=color_map,
        title="Average units purchased per client", text=agg["avg_units"].round(1),
    )
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Units")
    c3.plotly_chart(style(fig), width="stretch")

    fin = agg.melt(
        id_vars="segment", value_vars=["loan_pct", "investment_pct", "office_pct"],
        var_name="metric", value_name="pct",
    )
    fin["metric"] = fin["metric"].map(
        {"loan_pct": "Loan applied", "investment_pct": "Investment purpose", "office_pct": "Office units"}
    )
    fig = px.bar(
        fin, x="segment", y="pct", color="metric", barmode="group",
        title="Financing, investment and unit type (%)",
        color_discrete_sequence=["#2a9d8f", "#1f4e79", "#e07b39"],
    )
    fig.update_layout(xaxis_title="", yaxis_title="%")
    c4.plotly_chart(style(fig), width="stretch")

    c5, c6 = st.columns(2)
    channel = (
        df.groupby(["segment", "referral_channel"]).size()
        .groupby(level=0).transform(lambda s: s / s.sum() * 100)
        .reset_index(name="pct")
    )
    fig = px.bar(
        channel, x="segment", y="pct", color="referral_channel", barmode="stack",
        title="Referral channel mix by segment (%)",
        color_discrete_sequence=["#1f4e79", "#2a9d8f", "#e07b39"],
    )
    fig.update_layout(xaxis_title="", yaxis_title="% of clients")
    c5.plotly_chart(style(fig), width="stretch")

    sample = df.sample(min(len(df), 1500), random_state=config.RANDOM_STATE)
    fig = px.scatter(
        sample, x="n_units", y="total_spend", color="segment",
        color_discrete_map=color_map, opacity=0.65,
        title="Units purchased vs total spend",
        labels={"n_units": "Units purchased", "total_spend": "Total spend (USD)"},
    )
    c6.plotly_chart(style(fig), width="stretch")

    by_type = df.groupby(["client_type", "acquisition_purpose"]).size().reset_index(name="clients")
    fig = px.bar(
        by_type, x="client_type", y="clients", color="acquisition_purpose", barmode="group",
        title="Acquisition purpose by client type",
        color_discrete_sequence=["#1f4e79", "#e07b39"],
    )
    fig.update_layout(xaxis_title="", yaxis_title="Clients")
    st.plotly_chart(style(fig, 340), width="stretch")


# ---------------------------------------------------------------------------
# Page 3: geography
# ---------------------------------------------------------------------------
def geography():
    metric_label = st.selectbox(
        "Map metric",
        ["Number of clients", "Investment share (%)", "Loan share (%)", "Average total spend"],
    )

    def summarise(frame: pd.DataFrame, key: str) -> pd.DataFrame:
        out = frame.groupby(key).agg(
            clients=("client_id", "count"),
            investment=("acquisition_purpose", lambda s: (s == "Investment").mean() * 100),
            loan=("loan_applied", lambda s: (s == "Yes").mean() * 100),
            spend=("total_spend", "mean"),
            top_segment=("segment", lambda s: s.value_counts().index[0]),
        ).reset_index()
        return out

    column = {
        "Number of clients": "clients",
        "Investment share (%)": "investment",
        "Loan share (%)": "loan",
        "Average total spend": "spend",
    }[metric_label]

    by_country = summarise(df, "country")
    by_country["iso_name"] = by_country["country"].replace(COUNTRY_NAMES)
    fig = px.choropleth(
        by_country, locations="iso_name", locationmode="country names",
        color=column, hover_name="country",
        hover_data={"iso_name": False, "clients": True, "top_segment": True},
        color_continuous_scale="Blues", title=f"{metric_label} by country of residence",
    )
    fig.update_geos(showframe=False, showcoastlines=False, projection_type="natural earth")
    st.plotly_chart(style(fig, 460), width="stretch")

    us = df[df["country"] == "USA"].copy()
    us["state"] = us["region"].map(US_STATES)
    us = us.dropna(subset=["state"])
    left, right = st.columns(2)
    if not us.empty:
        by_state = summarise(us, "state")
        fig = px.choropleth(
            by_state, locations="state", locationmode="USA-states", scope="usa",
            color=column, hover_data=["clients", "top_segment"],
            color_continuous_scale="Blues", title=f"{metric_label} by US state",
        )
        left.plotly_chart(style(fig, 400), width="stretch")
    else:
        left.info("No US clients in the current selection.")

    top_regions = df["region"].value_counts().head(12).index
    mix = (
        df[df["region"].isin(top_regions)]
        .groupby(["region", "segment"]).size().reset_index(name="clients")
    )
    order = df["region"].value_counts().head(12).index.tolist()
    fig = px.bar(
        mix, y="region", x="clients", color="segment", orientation="h",
        color_discrete_map=color_map, title="Segment mix in the 12 largest regions",
        category_orders={"region": order[::-1]},
    )
    fig.update_layout(xaxis_title="Clients", yaxis_title="")
    right.plotly_chart(style(fig, 400), width="stretch")

    st.subheader("Segment distribution by country")
    country_mix = (
        df.groupby(["country", "segment"]).size()
        .groupby(level=0).transform(lambda s: s / s.sum() * 100)
        .unstack(fill_value=0).reindex(columns=segments, fill_value=0)
    )
    fig = px.imshow(
        country_mix.round(1), text_auto=True, aspect="auto",
        color_continuous_scale="Blues", labels=dict(color="% of country clients"),
    )
    st.plotly_chart(style(fig, 420), width="stretch")

    st.subheader("Regional summary")
    table = summarise(df, "region").sort_values("clients", ascending=False)
    table.columns = ["Region", "Clients", "Investment %", "Loan %", "Avg total spend", "Leading segment"]
    st.dataframe(
        table.round(1), width="stretch", hide_index=True,
        column_config={"Avg total spend": st.column_config.NumberColumn(format="$%d")},
    )


# ---------------------------------------------------------------------------
# Page 4: segment insights
# ---------------------------------------------------------------------------
def insights():
    chosen = st.selectbox("Segment", ["All segments"] + segments)
    subset = df if chosen == "All segments" else df[df["segment"] == chosen]
    if subset.empty:
        st.info("This segment has no clients under the current filters.")
        return

    if chosen != "All segments":
        description = profiles.loc[profiles["segment"] == chosen, "description"]
        if not description.empty:
            st.info(f"Profile of full segment: {description.iloc[0]}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clients", f"{len(subset):,}")
    c2.metric("Average age", f"{subset['age'].mean():.1f}")
    c3.metric("Investment share", f"{(subset['acquisition_purpose'] == 'Investment').mean() * 100:.1f}%")
    c4.metric("Loan share", f"{(subset['loan_applied'] == 'Yes').mean() * 100:.1f}%")

    st.subheader("Descriptive statistics")
    numeric_cols = {
        "age": "Age",
        "satisfaction_score": "Satisfaction score",
        "n_units": "Units purchased",
        "total_spend": "Total spend",
        "avg_price": "Average unit price",
        "office_share": "Office share",
    }
    stats = subset[list(numeric_cols)].describe().T.rename(index=numeric_cols)
    st.dataframe(stats.round(2), width="stretch")

    st.subheader("Segment comparison")
    cmp = df.groupby("segment").agg(
        Clients=("client_id", "count"),
        Age=("age", "mean"),
        Satisfaction=("satisfaction_score", "mean"),
        Units=("n_units", "mean"),
        Spend=("total_spend", "mean"),
        UnitPrice=("avg_price", "mean"),
        Investment=("acquisition_purpose", lambda s: (s == "Investment").mean() * 100),
        Loan=("loan_applied", lambda s: (s == "Yes").mean() * 100),
        Corporate=("client_type", lambda s: (s == "Corporate").mean() * 100),
        International=("country", lambda s: (s != "USA").mean() * 100),
    ).reindex(segments).dropna()
    st.dataframe(
        cmp.round(1), width="stretch",
        column_config={
            "Spend": st.column_config.NumberColumn(format="$%d"),
            "UnitPrice": st.column_config.NumberColumn("Unit price", format="$%d"),
            "Investment": st.column_config.NumberColumn("Investment %"),
            "Loan": st.column_config.NumberColumn("Loan %"),
            "Corporate": st.column_config.NumberColumn("Corporate %"),
            "International": st.column_config.NumberColumn("International %"),
        },
    )

    # Radar chart on min-max scaled profile metrics
    radar_cols = ["Age", "Satisfaction", "Units", "Spend", "Investment", "Loan", "International"]
    scaled = (cmp[radar_cols] - cmp[radar_cols].min()) / (cmp[radar_cols].max() - cmp[radar_cols].min()).replace(0, 1)
    fig = go.Figure()
    for seg in scaled.index:
        if chosen in ("All segments", seg):
            fig.add_trace(go.Scatterpolar(
                r=scaled.loc[seg].tolist() + [scaled.loc[seg].iloc[0]],
                theta=radar_cols + [radar_cols[0]], name=seg,
                line=dict(color=color_map[seg]),
            ))
    fig.update_layout(title="Relative profile (0 = lowest segment, 1 = highest segment)",
                      polar=dict(radialaxis=dict(range=[0, 1])))
    left, right = st.columns([3, 2])
    left.plotly_chart(style(fig, 440), width="stretch")

    with right:
        st.markdown("**Leading attributes in the selection**")
        st.write(f"Top country: {subset['country'].value_counts().index[0]}")
        st.write(f"Top region: {subset['region'].value_counts().index[0]}")
        st.write(f"Top referral channel: {subset['referral_channel'].value_counts().index[0]}")
        st.write(f"Corporate clients: {(subset['client_type'] == 'Corporate').sum():,}")
        st.write(f"Average total spend: {money(subset['total_spend'].mean())}")

    st.subheader("Distribution of key variables")
    variable = st.selectbox("Variable", list(numeric_cols.values()))
    key = {v: k for k, v in numeric_cols.items()}[variable]
    fig = px.histogram(
        df if chosen == "All segments" else subset, x=key, color="segment",
        color_discrete_map=color_map, nbins=30, barmode="overlay", opacity=0.7,
        title=f"{variable} distribution", labels={key: variable},
    )
    st.plotly_chart(style(fig, 360), width="stretch")

    st.subheader("Client list")
    cols = ["client_id", "segment", "client_type", "country", "region", "age",
            "acquisition_purpose", "loan_applied", "referral_channel",
            "satisfaction_score", "n_units", "total_spend"]
    st.dataframe(subset[cols].round(2), width="stretch", hide_index=True, height=320)
    st.download_button(
        "Download selection as CSV", subset[cols].to_csv(index=False).encode(),
        file_name="segment_clients.csv", mime="text/csv",
    )


{
    "Buyer Segmentation Overview": overview,
    "Investor Behavior Dashboard": behavior,
    "Geographic Buyer Analysis": geography,
    "Segment Insights Panel": insights,
}[page]()
