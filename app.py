import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Customer Segmentation", layout="wide")
st.title("👥 Customer Segmentation Dashboard")

# ── Sidebar ───────────────────────────────────────────────────
st.sidebar.header("Controls")
uploaded = st.sidebar.file_uploader("Import CSV / Excel", type=["csv","xlsx"])
k = st.sidebar.slider("Number of segments (K)", 2, 6, 4)

# ── Load data ─────────────────────────────────────────────────
@st.cache_data
def generate_sample():
    np.random.seed(42)
    n = 2400
    df = pd.DataFrame({
        "CustomerID": range(1, n+1),
        "Age":        np.concatenate([np.random.normal(42,8,600), np.random.normal(26,5,700),
                                      np.random.normal(51,9,600), np.random.normal(35,7,500)]).astype(int),
        "Income":     np.concatenate([np.random.normal(95000,12000,600), np.random.normal(38000,8000,700),
                                      np.random.normal(62000,10000,600), np.random.normal(29000,5000,500)]),
        "AnnualSpend":np.concatenate([np.random.normal(2840,400,600),  np.random.normal(620,150,700),
                                      np.random.normal(410,100,600),   np.random.normal(195,60,500)]),
        "Visits":     np.concatenate([np.random.normal(18,3,600), np.random.normal(22,4,700),
                                      np.random.normal(6,2,600),  np.random.normal(9,3,500)]).astype(int),
        "LoyaltyScore":np.concatenate([np.random.normal(88,6,600), np.random.normal(54,10,700),
                                       np.random.normal(41,8,600), np.random.normal(38,9,500)]),
        "ItemsPerOrder":np.concatenate([np.random.normal(4.2,0.8,600), np.random.normal(2.8,0.6,700),
                                        np.random.normal(3.1,0.7,600), np.random.normal(1.9,0.5,500)]),
        "Gender":     np.random.choice(["Male","Female"], n)
    })
    df = df.clip(lower=0)
    return df

if uploaded:
    df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
    st.sidebar.success(f"Loaded {len(df):,} rows")
else:
    df = generate_sample()
    st.sidebar.info("Using sample data")

# ── K-Means Clustering ────────────────────────────────────────
features = ["Age","Income","AnnualSpend","Visits","LoyaltyScore","ItemsPerOrder"]
available = [f for f in features if f in df.columns]

scaler = StandardScaler()
X = scaler.fit_transform(df[available])
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df["Segment"] = kmeans.fit_predict(X)

seg_names = {i: f"Segment {i+1}" for i in range(k)}
df["Segment Name"] = df["Segment"].map(seg_names)

colors = px.colors.qualitative.Set2[:k]

# ── KPI Cards ─────────────────────────────────────────────────
c1,c2,c3,c4,c5 = st.columns(5)
c1.metric("Total customers",   f"{len(df):,}")
c2.metric("Segments",          k)
if "AnnualSpend" in df.columns:
    c3.metric("Avg annual spend",  f"${df['AnnualSpend'].mean():,.0f}")
if "LoyaltyScore" in df.columns:
    c4.metric("Avg loyalty score", f"{df['LoyaltyScore'].mean():.0f}/100")
top = df["Segment Name"].value_counts().idxmax()
c5.metric("Largest segment",   top)

st.divider()

# ── Scatter Plot ──────────────────────────────────────────────
col1, col2 = st.columns(2)
with col1:
    st.subheader("Cluster scatter plot")
    x_ax = st.selectbox("X axis", available, index=0)
    y_ax = st.selectbox("Y axis", available, index=2)
    fig = px.scatter(df, x=x_ax, y=y_ax, color="Segment Name",
                     color_discrete_sequence=colors, opacity=0.7,
                     hover_data=["CustomerID"] if "CustomerID" in df.columns else None)
    fig.update_layout(margin=dict(t=10,b=0), legend_title="Segment")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Segment size distribution")
    seg_counts = df["Segment Name"].value_counts().reset_index()
    seg_counts.columns = ["Segment","Count"]
    fig2 = px.pie(seg_counts, names="Segment", values="Count", hole=0.55,
                  color_discrete_sequence=colors)
    fig2.update_layout(margin=dict(t=10,b=0))
    st.plotly_chart(fig2, use_container_width=True)

# ── Segment Profiles ──────────────────────────────────────────
st.subheader("Segment profiles")
profile = df.groupby("Segment Name")[available].mean().round(1)
st.dataframe(profile.style.background_gradient(cmap="Blues", axis=0), use_container_width=True)

# ── Bar Charts ────────────────────────────────────────────────
col3, col4 = st.columns(2)
with col3:
    if "AnnualSpend" in df.columns:
        st.subheader("Avg spend by segment")
        spend = df.groupby("Segment Name")["AnnualSpend"].mean().reset_index()
        fig3 = px.bar(spend, x="Segment Name", y="AnnualSpend",
                      color="Segment Name", color_discrete_sequence=colors)
        fig3.update_layout(showlegend=False, margin=dict(t=10,b=0))
        st.plotly_chart(fig3, use_container_width=True)

with col4:
    if "LoyaltyScore" in df.columns:
        st.subheader("Loyalty score by segment")
        loyalty = df.groupby("Segment Name")["LoyaltyScore"].mean().reset_index()
        fig4 = px.bar(loyalty, x="Segment Name", y="LoyaltyScore",
                      color="Segment Name", color_discrete_sequence=colors)
        fig4.update_layout(showlegend=False, margin=dict(t=10,b=0))
        st.plotly_chart(fig4, use_container_width=True)

# ── Raw Data ──────────────────────────────────────────────────
st.divider()
with st.expander("View raw data with segments"):
    st.dataframe(df, use_container_width=True)
    csv = df.to_csv(index=False).encode()
    st.download_button("Download segmented data as CSV", csv, "segmented_customers.csv", "text/csv")