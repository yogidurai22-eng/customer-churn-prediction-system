import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from datetime import datetime

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Telecom Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# LOAD FILES
# -----------------------------
model = joblib.load("churn_model.pkl")
features = joblib.load("features.pkl")
df = pd.read_csv("customer_churn.csv")

# -----------------------------
# SESSION STATE
# -----------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# -----------------------------
# CUSTOM CSS
# -----------------------------
st.markdown("""
<style>

.main{
    background-color:#0E1117;
}

h1,h2,h3{
    color:white;
}

.stMetric{
    background:#1E1E1E;
    padding:15px;
    border-radius:12px;
    text-align:center;
}

.stButton>button{
    width:100%;
    height:50px;
    border-radius:12px;
    font-size:18px;
    font-weight:bold;
    background:#00BFFF;
    color:white;
    border:none;
}

.stButton>button:hover{
    background:#009ACD;
    transform:scale(1.02);
}

[data-testid="stVerticalBlock"]{
    background:rgba(255,255,255,0.03);
    border-radius:15px;
    padding:15px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.image(
    "https://img.icons8.com/color/96/artificial-intelligence.png",
    width=80
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose Page",
    [
        "Prediction",
        "Analytics Dashboard",
        "About Project"
    ]
)

# -----------------------------
# ABOUT PAGE
# -----------------------------
if page == "About Project":

    st.title("📘 About Project")

    st.success("Telecom Customer Churn Prediction using Machine Learning")

    st.markdown("""
### Algorithm
- Logistic Regression

### Dataset
- IBM Telco Customer Churn Dataset

### Dataset Size
- 7043 Customers

### Features
- 31 Features

### Accuracy
- 80.27%

### Objective
To predict whether a telecom customer is likely to leave the company based on customer profile and service details.

### Technologies Used
- Python
- Pandas
- Scikit-Learn
- Streamlit
- Matplotlib
""")

    st.markdown("---")

    st.subheader("👨‍💻 Batch Members")

    st.write("""
621324104184 - Yogeshwaran D

621324104172 - S. M. Thilip

621324104180 - V. Vishal
""")

    st.stop()
# ==========================================================
# HOME PAGE
# ==========================================================

if page == "Prediction":

    st.title("📊 Telecom Customer Churn Prediction")

    st.caption(
        "Machine Learning Based Customer Retention Analytics"
    )

    # -----------------------------
    # TOP METRICS
    # -----------------------------

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Model Accuracy",
            "80.27%"
        )

    with c2:
        st.metric(
            "Customers",
            "7043"
        )

    with c3:
        st.metric(
            "Features",
            "31"
        )

    st.divider()

    st.subheader("📝 Customer Details")

    left, right = st.columns(2)

    # ==========================
    # LEFT SIDE
    # ==========================

    with left:

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=100,
            value=12
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            max_value=500.0,
            value=70.0
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        senior = st.selectbox(
            "Senior Citizen",
            ["No", "Yes"]
        )

        partner = st.selectbox(
            "Partner",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"]
        )

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            [
                "No",
                "Yes",
                "No phone service"
            ]
        )

    # ==========================
    # RIGHT SIDE
    # ==========================

    with right:

        internet_service = st.selectbox(
            "Internet Service",
            [
                "DSL",
                "Fiber optic",
                "No"
            ]
        )

        online_security = st.selectbox(
            "Online Security",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )

        online_backup = st.selectbox(
            "Online Backup",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )

        device_protection = st.selectbox(
            "Device Protection",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )

        tech_support = st.selectbox(
            "Tech Support",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )
                contract = st.selectbox(
            "Contract Type",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

        paperless = st.selectbox(
            "Paperless Billing",
            [
                "Yes",
                "No"
            ]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Credit card (automatic)",
                "Bank transfer (automatic)"
            ]
        )

    st.divider()

    if st.button("🔍 Predict Churn"):

        # Create DataFrame with all model features
        input_data = pd.DataFrame(
            0,
            index=[0],
            columns=features
        )

        # Numeric Features
        input_data.loc[0, "Tenure Months"] = tenure
        input_data.loc[0, "Monthly Charges"] = monthly_charges
        input_data.loc[0, "Total Charges"] = tenure * monthly_charges
        input_data.loc[0, "CLTV"] = 3000

        # Gender
        if "Gender_Male" in features:
            input_data.loc[0, "Gender_Male"] = (
                1 if gender == "Male" else 0
            )

        # Senior Citizen
        if "Senior Citizen_Yes" in features:
            input_data.loc[0, "Senior Citizen_Yes"] = (
                1 if senior == "Yes" else 0
            )

        # Partner
        if "Partner_Yes" in features:
            input_data.loc[0, "Partner_Yes"] = (
                1 if partner == "Yes" else 0
            )

        # Dependents
        if "Dependents_Yes" in features:
            input_data.loc[0, "Dependents_Yes"] = (
                1 if dependents == "Yes" else 0
            )

        # Phone Service
        if "Phone Service_Yes" in features:
            input_data.loc[0, "Phone Service_Yes"] = (
                1 if phone_service == "Yes" else 0
            )

        # Multiple Lines
        if "Multiple Lines_Yes" in features:
            input_data.loc[0, "Multiple Lines_Yes"] = (
                1 if multiple_lines == "Yes" else 0
            )

        if "Multiple Lines_No phone service" in features:
            input_data.loc[0, "Multiple Lines_No phone service"] = (
                1 if multiple_lines == "No phone service" else 0
            )

        # Internet Service
        if "Internet Service_Fiber optic" in features:
            input_data.loc[0, "Internet Service_Fiber optic"] = (
                1 if internet_service == "Fiber optic" else 0
            )

        if "Internet Service_No" in features:
            input_data.loc[0, "Internet Service_No"] = (
                1 if internet_service == "No" else 0
            )

        # Contract
        if "Contract_One year" in features:
            input_data.loc[0, "Contract_One year"] = (
                1 if contract == "One year" else 0
            )

        if "Contract_Two year" in features:
            input_data.loc[0, "Contract_Two year"] = (
                1 if contract == "Two year" else 0
            )

        # Paperless Billing
        if "Paperless Billing_Yes" in features:
            input_data.loc[0, "Paperless Billing_Yes"] = (
                1 if paperless == "Yes" else 0
            )

        # Payment Method
        if "Payment Method_Electronic check" in features:
            input_data.loc[0, "Payment Method_Electronic check"] = (
                1 if payment == "Electronic check" else 0
            )

        if "Payment Method_Mailed check" in features:
            input_data.loc[0, "Payment Method_Mailed check"] = (
                1 if payment == "Mailed check" else 0
            )

        if "Payment Method_Credit card (automatic)" in features:
            input_data.loc[0, "Payment Method_Credit card (automatic)"] = (
                1 if payment == "Credit card (automatic)" else 0
            )

        # ===== Remaining service mappings (Online Security, Backup, etc.)
        # Part 4-la complete pannuvom.
                # -----------------------------
        # Online Security
        # -----------------------------
        if "Online Security_Yes" in features:
            input_data.loc[0, "Online Security_Yes"] = (
                1 if online_security == "Yes" else 0
            )

        if "Online Security_No internet service" in features:
            input_data.loc[0, "Online Security_No internet service"] = (
                1 if online_security == "No internet service" else 0
            )

        # -----------------------------
        # Online Backup
        # -----------------------------
        if "Online Backup_Yes" in features:
            input_data.loc[0, "Online Backup_Yes"] = (
                1 if online_backup == "Yes" else 0
            )

        if "Online Backup_No internet service" in features:
            input_data.loc[0, "Online Backup_No internet service"] = (
                1 if online_backup == "No internet service" else 0
            )

        # -----------------------------
        # Device Protection
        # -----------------------------
        if "Device Protection_Yes" in features:
            input_data.loc[0, "Device Protection_Yes"] = (
                1 if device_protection == "Yes" else 0
            )

        if "Device Protection_No internet service" in features:
            input_data.loc[0, "Device Protection_No internet service"] = (
                1 if device_protection == "No internet service" else 0
            )

        # -----------------------------
        # Tech Support
        # -----------------------------
        if "Tech Support_Yes" in features:
            input_data.loc[0, "Tech Support_Yes"] = (
                1 if tech_support == "Yes" else 0
            )

        if "Tech Support_No internet service" in features:
            input_data.loc[0, "Tech Support_No internet service"] = (
                1 if tech_support == "No internet service" else 0
            )

        # -----------------------------
        # Streaming TV
        # -----------------------------
        if "Streaming TV_Yes" in features:
            input_data.loc[0, "Streaming TV_Yes"] = (
                1 if streaming_tv == "Yes" else 0
            )

        if "Streaming TV_No internet service" in features:
            input_data.loc[0, "Streaming TV_No internet service"] = (
                1 if streaming_tv == "No internet service" else 0
            )

        # -----------------------------
        # Streaming Movies
        # -----------------------------
        if "Streaming Movies_Yes" in features:
            input_data.loc[0, "Streaming Movies_Yes"] = (
                1 if streaming_movies == "Yes" else 0
            )

        if "Streaming Movies_No internet service" in features:
            input_data.loc[0, "Streaming Movies_No internet service"] = (
                1 if streaming_movies == "No internet service" else 0
            )

        # -----------------------------
        # Prediction
        # -----------------------------
        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0][1] * 100

        result = (
            "Customer Likely to Churn"
            if prediction == 1
            else "Customer Will Stay"
        )

        # Save History
        st.session_state.history.append({
            "Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
            "Risk": f"{probability:.2f}%",
            "Prediction": result
        })
                # ==========================================
        # PREDICTION RESULT
        # ==========================================

        st.divider()

        st.subheader("🎯 Prediction Result")

        st.progress(int(probability))

        st.metric(
            label="Churn Probability",
            value=f"{probability:.2f}%"
        )

        if probability < 30:
            st.success("🟢 Low Risk Customer")

        elif probability < 70:
            st.warning("🟡 Medium Risk Customer")

        else:
            st.error("🔴 High Risk Customer")

        if prediction == 1:

            st.error("""
⚠️ Prediction

Customer is likely to leave the telecom service.

Retention action is recommended.
""")

        else:

            st.success("""
✅ Prediction

Customer is likely to stay with the telecom service.
""")

        st.caption(
            f"Prediction Time : {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}"
        )

        # ==========================================
        # DOWNLOAD REPORT
        # ==========================================

        report = f"""
===============================
Customer Churn Prediction Report
===============================

Prediction Time :
{datetime.now().strftime("%d-%m-%Y %H:%M:%S")}

--------------------------------

Tenure :
{tenure}

Monthly Charges :
{monthly_charges}

Gender :
{gender}

Partner :
{partner}

Dependents :
{dependents}

Contract :
{contract}

Internet Service :
{internet_service}

Paperless Billing :
{paperless}

Payment Method :
{payment}

--------------------------------

Prediction :
{result}

Risk Score :
{probability:.2f} %

================================
"""

        st.download_button(
            label="📥 Download Prediction Report",
            data=report,
            file_name="Customer_Churn_Report.txt",
            mime="text/plain"
        )
        # ==========================================================
# ANALYTICS DASHBOARD
# ==========================================================

if page == "Analytics Dashboard":

    st.title("📊 Customer Analytics Dashboard")

    st.caption("Dataset Insights and Customer Statistics")

    st.divider()

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Total Customers",
            len(df)
        )

    with c2:
        st.metric(
            "Churn Customers",
            int(df["Churn Value"].sum())
        )

    with c3:
        st.metric(
            "Retention Rate",
            f"{((len(df)-df['Churn Value'].sum())/len(df)*100):.2f}%"
        )

    st.divider()

    col1, col2 = st.columns(2)

    # ======================================
    # PIE CHART
    # ======================================

    with col1:

        st.subheader("🥧 Churn Distribution")

        churn = df["Churn Value"].value_counts()

        fig, ax = plt.subplots(figsize=(5,5))

        ax.pie(
            churn,
            labels=["Stay","Churn"],
            autopct="%1.1f%%",
            startangle=90
        )

        ax.set_title("Customer Churn")

        st.pyplot(fig)

    # ======================================
    # BAR CHART
    # ======================================

    with col2:

        st.subheader("📊 Contract Distribution")

        contract = df["Contract"].value_counts()

        fig, ax = plt.subplots(figsize=(6,4))

        contract.plot(
            kind="bar",
            ax=ax
        )

        ax.set_xlabel("Contract Type")

        ax.set_ylabel("Customers")

        st.pyplot(fig)

    st.divider()

    col3, col4 = st.columns(2)

    # ======================================
    # MONTHLY CHARGES HISTOGRAM
    # ======================================

    with col3:

        st.subheader("📈 Monthly Charges")

        fig, ax = plt.subplots(figsize=(6,4))

        ax.hist(
            df["Monthly Charges"],
            bins=20
        )

        ax.set_xlabel("Monthly Charges")

        ax.set_ylabel("Count")

        st.pyplot(fig)

    # ======================================
    # TENURE HISTOGRAM
    # ======================================

    with col4:

        st.subheader("📉 Tenure Distribution")

        fig, ax = plt.subplots(figsize=(6,4))

        ax.hist(
            df["Tenure Months"],
            bins=20
        )

        ax.set_xlabel("Tenure")

        ax.set_ylabel("Customers")

        st.pyplot(fig)
        # ==========================================================
# PREDICTION HISTORY
# ==========================================================

st.divider()

st.subheader("📋 Prediction History")

if len(st.session_state.history) > 0:

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        history_df,
        use_container_width=True
    )

    csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Prediction History",
        data=csv,
        file_name="prediction_history.csv",
        mime="text/csv"
    )

    if st.button("🗑 Clear Prediction History"):

        st.session_state.history = []

        st.success("Prediction history cleared successfully.")

        st.rerun()

else:

    st.info("No predictions available yet.")

# ==========================================================
# DATASET OVERVIEW
# ==========================================================

st.divider()

st.subheader("📑 Dataset Overview")

col1, col2 = st.columns(2)

with col1:

    st.write("### Dataset Shape")

    st.write(f"Rows : {df.shape[0]}")

    st.write(f"Columns : {df.shape[1]}")

with col2:

    st.write("### Missing Values")

    st.write(df.isnull().sum())

# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.markdown(
"""
### 👨‍💻 Developed By

**Batch Members**

- Yogeshwaran D (621324104184)
- S. M. Thilip (621324104172)
- V. Vishal (621324104180)

---

**Project Title**

**Telecom Customer Churn Prediction Using Machine Learning**

**Department of Computer Science and Engineering**
"""
)

st.caption("© 2026 Telecom Customer Churn Prediction Project")
