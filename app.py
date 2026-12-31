import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title="Fraud Guard AI", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
.stApp {background: linear-gradient(135deg,#0b1020 0%,#111b35 55%,#18264a 100%); color:#f4f7ff;}
section[data-testid="stSidebar"] {background:#101a32;}
div[data-testid="stMetric"] {background:#172542;border:1px solid #2c4169;padding:18px;border-radius:15px;}
.hero {padding:26px 30px;border-radius:20px;background:linear-gradient(110deg,#263e75,#432b78);margin-bottom:18px;border:1px solid #5067a0;}
.hero h1 {color:white;margin:0;font-size:35px;}
.hero p {color:#d7e2ff;margin:8px 0 0 0;}
.small-note {color:#aab9d7;font-size:13px;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def build_model():
    rng = np.random.default_rng(42)
    n = 5000
    amount = rng.lognormal(mean=3.2, sigma=1.0, size=n)
    hour = rng.integers(0, 24, n)
    distance = rng.exponential(20, n)
    international = rng.integers(0, 2, n)
    # Educational synthetic labels; not real banking data.
    score = (amount > 500).astype(int)*1.2 + (distance > 60).astype(int)*1.0 + international*1.0 + ((hour < 5) | (hour > 22)).astype(int)*0.8
    probability = 1/(1+np.exp(-(score-2.4)))
    fraud = (rng.random(n) < probability*0.22).astype(int)
    X = pd.DataFrame({"amount":amount, "hour":hour, "distance":distance, "international":international})
    X_train, X_test, y_train, y_test = train_test_split(X, fraud, test_size=.2, random_state=42, stratify=fraud)
    model = RandomForestClassifier(n_estimators=120, max_depth=8, class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)
    return model, X_test, y_test, X, fraud

model, X_test, y_test, X, y = build_model()
pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)

with st.sidebar:
    st.markdown("## 🛡️ FRAUD GUARD AI")
    st.caption("Smart transaction monitoring")
    page = st.radio("NAVIGATION", ["Dashboard", "Check Transaction", "Analytics", "About Project"])
    st.divider()
    st.markdown("**Model status**")
    st.success("Demo model ready")
    st.caption("Educational prototype • Synthetic data")

if page == "Dashboard":
    st.markdown("""<div class="hero"><h1>🛡️ Fraud Detection Dashboard</h1>
    <p>Monitor transactions • Identify suspicious activity • Protect digital payments</p></div>""", unsafe_allow_html=True)
    total = len(X)
    fraud_count = int(y.sum())
    safe_count = total - fraud_count
    a,b,c,d = st.columns(4)
    a.metric("Total Transactions", f"{total:,}", "Demo dataset")
    b.metric("Fraud Detected", f"{fraud_count:,}", "Flagged")
    c.metric("Safe Transactions", f"{safe_count:,}", "Not flagged")
    d.metric("Model Accuracy", f"{accuracy*100:.1f}%", "Test split")
    st.markdown("### Transaction overview")
    left,right = st.columns(2)
    summary = pd.DataFrame({"Status":["Safe","Fraud"],"Transactions":[safe_count,fraud_count]})
    with left:
        fig = px.pie(summary, names="Status", values="Transactions", hole=.62,
                     color="Status", color_discrete_map={"Safe":"#27c7a5","Fraud":"#ff647c"})
        fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",legend_title="")
        st.plotly_chart(fig,use_container_width=True)
    with right:
        bins = pd.cut(X["amount"], bins=[0,50,100,250,500,1000,5000], include_lowest=True)
        amt = pd.DataFrame({"Amount Range":bins.astype(str),"Status":np.where(y==1,"Fraud","Safe")})
        counts = amt.groupby(["Amount Range","Status"], observed=False).size().reset_index(name="Count")
        fig2 = px.bar(counts,x="Amount Range",y="Count",color="Status",barmode="group",
                      color_discrete_map={"Safe":"#27c7a5","Fraud":"#ff647c"})
        fig2.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",xaxis_title="Transaction amount range")
        st.plotly_chart(fig2,use_container_width=True)
    st.markdown('<p class="small-note">Note: All displayed transactions are artificially generated for academic demonstration. This is not a real banking security system.</p>', unsafe_allow_html=True)

elif page == "Check Transaction":
    st.markdown("""<div class="hero"><h1>🔍 Check a Transaction</h1>
    <p>Enter sample transaction details to estimate whether it looks suspicious.</p></div>""", unsafe_allow_html=True)
    with st.form("transaction_form"):
        col1,col2 = st.columns(2)
        amount = col1.number_input("Transaction amount (₹)", min_value=1.0, max_value=1000000.0, value=2500.0, step=100.0)
        hour = col2.slider("Transaction time (hour)",0,23,14)
        distance = col1.number_input("Distance from usual location (km)",min_value=0.0,max_value=10000.0,value=5.0)
        international = col2.selectbox("International transaction?",["No","Yes"])
        submitted = st.form_submit_button("🛡️ Analyse Transaction", use_container_width=True)
    if submitted:
        sample = pd.DataFrame([{"amount":amount,"hour":hour,"distance":distance,"international":1 if international=="Yes" else 0}])
        probability = float(model.predict_proba(sample)[0][1])
        if probability >= .5:
            st.error("⚠️ Suspicious transaction — please review")
        else:
            st.success("✅ Transaction appears less suspicious")
        st.progress(probability, text=f"Demo model fraud score: {probability*100:.1f}%")
        st.caption("This score is a classroom demonstration, not a real-world fraud probability or financial decision.")

elif page == "Analytics":
    st.markdown("""<div class="hero"><h1>📊 Transaction Analytics</h1>
    <p>Explore patterns in the synthetic demonstration dataset.</p></div>""", unsafe_allow_html=True)
    data = X.copy()
    data["Status"] = np.where(y==1,"Fraud","Safe")
    c1,c2 = st.columns(2)
    with c1:
        fig=px.histogram(data,x="hour",color="Status",nbins=24,barmode="overlay",opacity=.8,
                         color_discrete_map={"Safe":"#27c7a5","Fraud":"#ff647c"},title="Transactions by hour")
        fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig,use_container_width=True)
    with c2:
        fig=px.box(data,x="Status",y="amount",color="Status",points=False,
                   color_discrete_map={"Safe":"#27c7a5","Fraud":"#ff647c"},title="Amount distribution")
        fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig,use_container_width=True)
    st.markdown("### Sample records")
    st.dataframe(data.head(15),use_container_width=True)

else:
    st.markdown("""<div class="hero"><h1>ℹ️ About the Project</h1>
    <p>Credit Card Fraud Detection using Python and Machine Learning</p></div>""", unsafe_allow_html=True)
    st.markdown("""
    ### Project objective
    To demonstrate how machine learning can analyse transaction features and flag potentially suspicious activity.

    ### Technologies used
    - **Python** – programming language
    - **Streamlit** – website-style user interface
    - **Pandas & NumPy** – data handling
    - **Plotly** – interactive charts
    - **Scikit-learn** – Random Forest classification model

    ### How it works
    1. Generate an artificial transaction dataset.
    2. Train a Random Forest classification model.
    3. Enter sample transaction details.
    4. Display a demo risk score and visual analytics.

    ### Important limitation
    This is an academic prototype using synthetic data and simplified features. It is not trained on real bank records, and its predictions must not be used to approve, reject, or block actual payments.
    """)
    st.info("For a college submission, include your own name, department, college, guide name and screenshots in the final report.")
