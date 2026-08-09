import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Telecom Customer Churn Prediction",
    page_icon="📡",
    layout="wide"
)

# -----------------------------
# LOAD MODEL & DATA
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
# CSS
# -----------------------------
st.markdown("""
<style>

.main{
    background-color:#0E1117;
}

.stButton>button{
    width:100%;
    height:50px;
    border-radius:10px;
    font-size:18px;
    font-weight:bold;
}

div[data-testid="metric-container"]{
    background:#1e1e1e;
    border-radius:12px;
    padding:15px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title(" Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        " Home",
        " Prediction",
        " Analytics",
        "ℹ About"
    ]
)

# -----------------------------
# HOME PAGE
# -----------------------------
if page == " Home":

    st.title("Telecom Customer Churn Prediction")

    st.write(
        "Machine Learning based Telecom Customer Retention System."
    )

    c1,c2,c3,c4 = st.columns(4)

    c1.metric("Customers",7043)
    c2.metric("Features",31)
    c3.metric("Accuracy","80.27%")
    c4.metric(
        "Churn Rate",
        f"{df['Churn Value'].mean()*100:.2f}%"
    )

    st.info(
        "👈 Select Prediction from the sidebar to start."
    )

# -----------------------------
# ABOUT PAGE
# -----------------------------
if page=="ℹ About":

    st.title("About Project")

    st.write("""
### Project

Telecom Customer Churn Prediction

### Algorithm

Logistic Regression

### Dataset

IBM Telco Customer Churn

### Technologies

Python

Streamlit

Scikit-Learn

Plotly

Pandas

### Team Members

Yogeshwaran D

S.M.Thilip

V.Vishal
""")
# -----------------------------
# PREDICTION PAGE
# -----------------------------

if page == " Prediction":

    st.title(" Customer Churn Prediction")

    st.write("Enter customer details below")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        tenure = st.number_input(
            "Tenure Months",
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
            ["Male","Female"]
        )

        senior = st.selectbox(
            "Senior Citizen",
            ["No","Yes"]
        )

        partner = st.selectbox(
            "Partner",
            ["Yes","No"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["Yes","No"]
        )

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes","No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            [
                "No",
                "Yes",
                "No phone service"
            ]
        )

    with col2:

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

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    st.divider()

    predict = st.button(
        " Predict Churn",
        use_container_width=True
    )
    if predict:

        # Create empty dataframe with all model features
        input_data = pd.DataFrame(
            0,
            index=[0],
            columns=features
        )

        # -----------------------------
        # Numeric Features
        # -----------------------------
        input_data.loc[0, "Tenure Months"] = tenure
        input_data.loc[0, "Monthly Charges"] = monthly_charges
        input_data.loc[0, "Total Charges"] = tenure * monthly_charges
        input_data.loc[0, "CLTV"] = 3000

        # -----------------------------
        # Basic Features
        # -----------------------------
        input_data.loc[0, "Gender_Male"] = 1 if gender == "Male" else 0

        input_data.loc[0, "Senior Citizen_Yes"] = 1 if senior == "Yes" else 0

        input_data.loc[0, "Partner_Yes"] = 1 if partner == "Yes" else 0

        input_data.loc[0, "Dependents_Yes"] = 1 if dependents == "Yes" else 0

        input_data.loc[0, "Phone Service_Yes"] = 1 if phone_service == "Yes" else 0

        # -----------------------------
        # Multiple Lines
        # -----------------------------
        if multiple_lines == "Yes":
            input_data.loc[0, "Multiple Lines_Yes"] = 1

        elif multiple_lines == "No phone service":
            input_data.loc[0, "Multiple Lines_No phone service"] = 1

        # -----------------------------
        # Internet Service
        # -----------------------------
        if internet_service == "Fiber optic":
            input_data.loc[0, "Internet Service_Fiber optic"] = 1

        elif internet_service == "No":
            input_data.loc[0, "Internet Service_No"] = 1

        # -----------------------------
        # Online Security
        # -----------------------------
        if online_security == "Yes":
            input_data.loc[0, "Online Security_Yes"] = 1

        elif online_security == "No internet service":
            input_data.loc[0, "Online Security_No internet service"] = 1

        # -----------------------------
        # Online Backup
        # -----------------------------
        if online_backup == "Yes":
            input_data.loc[0, "Online Backup_Yes"] = 1

        elif online_backup == "No internet service":
            input_data.loc[0, "Online Backup_No internet service"] = 1

        # -----------------------------
        # Device Protection
        # -----------------------------
        if device_protection == "Yes":
            input_data.loc[0, "Device Protection_Yes"] = 1

        elif device_protection == "No internet service":
            input_data.loc[0, "Device Protection_No internet service"] = 1
                # -----------------------------
        # Tech Support
        # -----------------------------
        if tech_support == "Yes":
            input_data.loc[0, "Tech Support_Yes"] = 1

        elif tech_support == "No internet service":
            input_data.loc[0, "Tech Support_No internet service"] = 1

        # -----------------------------
        # Streaming TV
        # -----------------------------
        if streaming_tv == "Yes":
            input_data.loc[0, "Streaming TV_Yes"] = 1

        elif streaming_tv == "No internet service":
            input_data.loc[0, "Streaming TV_No internet service"] = 1

        # -----------------------------
        # Streaming Movies
        # -----------------------------
        if streaming_movies == "Yes":
            input_data.loc[0, "Streaming Movies_Yes"] = 1

        elif streaming_movies == "No internet service":
            input_data.loc[0, "Streaming Movies_No internet service"] = 1

        # -----------------------------
        # Contract
        # -----------------------------
        if contract == "One year":
            input_data.loc[0, "Contract_One year"] = 1

        elif contract == "Two year":
            input_data.loc[0, "Contract_Two year"] = 1

        # -----------------------------
        # Paperless Billing
        # -----------------------------
        if paperless == "Yes":
            input_data.loc[0, "Paperless Billing_Yes"] = 1

        # -----------------------------
        # Payment Method
        # -----------------------------
        if payment_method == "Electronic check":
            input_data.loc[0, "Payment Method_Electronic check"] = 1

        elif payment_method == "Mailed check":
            input_data.loc[0, "Payment Method_Mailed check"] = 1

        elif payment_method == "Credit card (automatic)":
            input_data.loc[0, "Payment Method_Credit card (automatic)"] = 1

        # -----------------------------
        # MODEL PREDICTION
        # -----------------------------
        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0][1] * 100

        result = "Stay"

        if prediction == 1:
            result = "Churn"

        # Save Prediction History
        st.session_state.history.append({
            "Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
            "Probability": f"{probability:.2f}%",
            "Prediction": result
        })
            # ==============================
        # PREDICTION RESULT
        # ==============================

        st.divider()

        st.subheader("🎯 Prediction Result")

        st.metric(
            label="Churn Probability",
            value=f"{probability:.2f}%"
        )

        st.progress(int(probability))

        # -----------------------------
        # Risk Level
        # -----------------------------

        if probability < 30:

            st.success("🟢 Low Risk Customer")

            recommendation = """
✅ AI Recommendation

• Customer is likely to stay.
• Continue current service.
• Offer loyalty rewards.
"""

        elif probability < 70:

            st.warning("🟡 Medium Risk Customer")

            recommendation = """
⚠ AI Recommendation

• Contact the customer.
• Offer a small discount.
• Improve customer engagement.
"""

        else:

            st.error("🔴 High Risk Customer")

            recommendation = """
🚨 AI Recommendation

• Contact immediately.
• Offer special retention plan.
• Provide premium customer support.
• Give promotional offers.
"""

        # -----------------------------
        # Final Prediction
        # -----------------------------

        if prediction == 1:

            st.error("⚠ Customer is Likely to Churn")

        else:

            st.success("✅ Customer is Likely to Stay")

        st.info(recommendation)

        st.caption(
            f"Prediction Time : {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}"
        )

        # ==============================
        # DOWNLOAD REPORT
        # ==============================

        report = f"""
==========================================
 TELECOM CUSTOMER CHURN REPORT
==========================================

Prediction Time :
{datetime.now().strftime("%d-%m-%Y %H:%M:%S")}

------------------------------------------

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

Internet Service :
{internet_service}

Contract :
{contract}

Paperless Billing :
{paperless}

Payment Method :
{payment_method}

------------------------------------------

Prediction :
{result}

Risk Score :
{probability:.2f} %

==========================================
"""

        st.download_button(
            "📥 Download Report",
            report,
            file_name="Customer_Churn_Report.txt",
            mime="text/plain"
        )
    # ==========================================
# ANALYTICS PAGE
# ==========================================

if page == " Analytics":

    st.title(" Customer Analytics Dashboard")

    st.divider()

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Customers", len(df))
    c2.metric("Churn Customers", int(df["Churn Value"].sum()))
    c3.metric(
        "Retention Rate",
        f"{((len(df)-df['Churn Value'].sum())/len(df)*100):.2f}%"
    )

    st.divider()

    # -----------------------------
    # PIE CHART
    # -----------------------------
    col1, col2 = st.columns(2)

    with col1:

        churn = df["Churn Value"].replace({0:"Stay",1:"Churn"})

        fig = px.pie(
            names=churn,
            title="Customer Churn Distribution",
            hole=0.4
        )

        st.plotly_chart(fig, use_container_width=True)

    # -----------------------------
    # CONTRACT BAR CHART
    # -----------------------------
    with col2:

        contract = df["Contract"].value_counts().reset_index()

        contract.columns = ["Contract","Customers"]

        fig = px.bar(
            contract,
            x="Contract",
            y="Customers",
            title="Contract Type Distribution",
            text="Customers"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -----------------------------
    # MONTHLY CHARGES HISTOGRAM
    # -----------------------------
    col3, col4 = st.columns(2)

    with col3:

        fig = px.histogram(
            df,
            x="Monthly Charges",
            nbins=20,
            title="Monthly Charges Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    # -----------------------------
    # TENURE HISTOGRAM
    # -----------------------------
    with col4:

        fig = px.histogram(
            df,
            x="Tenure Months",
            nbins=20,
            title="Tenure Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -----------------------------
    # PREDICTION HISTORY
    # -----------------------------

    st.subheader("📋 Prediction History")

    if len(st.session_state.history) > 0:

        history_df = pd.DataFrame(st.session_state.history)

        st.dataframe(
            history_df,
            use_container_width=True
        )

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Download History",
            csv,
            file_name="Prediction_History.csv",
            mime="text/csv"
        )

    else:

        st.info("No prediction history available.")
    # ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
## 👨‍💻 Project Team

**Project Title**

Telecom Customer Churn Prediction Using Machine Learning

---

### Batch Members

👤 Yogeshwaran D (621324104184)

👤 S.M. Thilip (621324104172)

👤 V. Vishal (621324104180)

---

### Technologies Used

✅ Python

✅ Pandas

✅ Scikit-Learn

✅ Streamlit

✅ Plotly

✅ Machine Learning

---

### Dataset

IBM Telco Customer Churn Dataset

Records : 7043

Features : 31

Model Accuracy : 80.27%

---

### Future Scope

• Deep Learning Model

• Real-time Prediction

• SMS / Email Alerts

• Customer Recommendation System

• Cloud Deployment

• Mobile Application Support

""")

st.success("🎉 Project Executed Successfully")

st.caption(
    "© 2026 Telecom Customer Churn Prediction | Developed by Team"
)
    