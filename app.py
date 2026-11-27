import plotly.express as px
import streamlit as st

from src.model import load_model, predict_churn, risk_band
from src.data_processing import get_clean_data, TENURE_LABELS
st.set_page_config(page_title="Customer Churn Analysis", page_icon="📊" ,layout="wide")

@st.cache_data
def load():
    return get_clean_data()

df = load()
COLORS = {"Churned": "#EF553B", "Retained": "#636EFA"}

st.sidebar.title("Customer Analytics Platform")    
st.sidebar.header("Filters")

contracts = sorted(df["Contract"].unique())
internets = sorted(df["InternetService"].unique())
payments = sorted(df["PaymentMethod"].unique())

contract = st.sidebar.multiselect("Contract", contracts, default=contracts)
internet = st.sidebar.multiselect("Internet Service", internets, default=internets)
payment = st.sidebar.multiselect("Payment Method", payments, default=payments)

tmin, tmax = int(df["tenure"].min()), int(df["tenure"].max())
tenure_range = st.sidebar.slider("Tenure Range (months)", tmin, tmax, (tmin, tmax))
status = st.sidebar.radio("Churn Status", ["All", "Churned", "Retained"], horizontal=True)

f = df[
    df["Contract"].isin(contract)
    & df["InternetService"].isin(internet)
    & df["PaymentMethod"].isin(payment)
    & df["tenure"].between(*tenure_range)
]

if status != "All":
    f = f[f["ChurnLabel"] == status]

st.title("📊 Customer Analytics")
if f.empty:
    st.warning("No customers match the current filters.")
    st.stop()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Customers", f"{len(f):,}")
k2.metric("Churn Rate", f"{f['Churn'].mean():.1%}")
k3.metric("Avg Monthly Charge", f"${f['MonthlyCharges'].mean():.2f}")
k4.metric("Monthly Revenue", f"${f['MonthlyRevenue'].sum():,.0f}")
k5.metric("Churned Customers", f"{int(f['Churn'].sum()):,}")

@st.cache_resource      
def model():
    return load_model()

def churn_rate_bar(col, title, order=None):
    """Bar chart of churn rate per category of `col`."""
    g = f.groupby(col, observed=True)["Churn"].mean().reset_index()
    fig = px.bar(g, x=col, y="Churn", title=title,
                 text=g["Churn"].map("{:.1%}".format),
                 category_orders={col: order} if order else None)
    fig.update_yaxes(tickformat=".0%", title="Churn rate")
    fig.update_traces(marker_color="#EF553B")
    return fig

c1, c2 = st.columns(2)
with c1:
    dist = f["ChurnLabel"].value_counts().reset_index()
    st.plotly_chart(px.pie(dist, names="ChurnLabel", values="count", hole=0.5, title="Churn Distribution", color="ChurnLabel", color_discrete_map=COLORS), width="stretch")
with c2:
    st.plotly_chart(churn_rate_bar("Contract", "Churn Rate by Contract"), width="stretch")

c3, c4 = st.columns(2)
with c3:
    st.plotly_chart(churn_rate_bar("TenureGroup", "Churn Rate by Tenure", TENURE_LABELS),width="stretch")
with c4:
    st.plotly_chart(px.box(f, x="ChurnLabel", y="MonthlyCharges", color="ChurnLabel", color_discrete_map=COLORS, title="Monthly Charges vs Churn"),width="stretch")

c5, c6 = st.columns(2)
with c5:
    st.plotly_chart(churn_rate_bar("PaymentMethod", "Churn Rate by Payment Method"),width="stretch")
with c6:
    rev = f.groupby(["Contract", "InternetService"])["MonthlyRevenue"].sum().reset_index()
    st.plotly_chart(px.bar(rev, x="Contract", y="MonthlyRevenue", color="InternetService", title="Monthly Revenue by Customer Segment"), width="stretch")

st.subheader("Revenue / Customer Analysis")
sample = f.sample(min(len(f), 2500), random_state=1)   
st.plotly_chart(px.scatter(sample, x="tenure", y="MonthlyCharges", color="ChurnLabel",color_discrete_map=COLORS, opacity=0.6,title="Tenure vs Monthly Charges"), width="stretch")


st.divider()
st.header("🔮 Churn Prediction")

a, b = st.columns(2)
with a:
    p_tenure = st.number_input("Tenure (months)", 0, 72, 8)
    p_contract = st.selectbox("Contract", contracts)
    p_monthly = st.number_input("Monthly Charges ($)", 15.0, 130.0, 85.0, step=1.0)
with b:
    p_internet = st.selectbox("Internet Service", internets, index=1)
    p_pay = st.selectbox("Payment Method", payments, index=2)

if st.button("Predict", type="primary"):
    prob = predict_churn(model(), p_tenure, p_contract, p_monthly, p_internet, p_pay)
    band = risk_band(prob)
    st.metric("Churn Probability", f"{prob:.1%}")
    {"HIGH": st.error, "MEDIUM": st.warning, "LOW": st.success}[band](
        f"Predicted Churn: {'YES' if prob >= 0.5 else 'NO'} | Risk: {band}")
    st.progress(min(prob, 1.0))