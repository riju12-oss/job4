import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report
)

# ==================================
# PAGE CONFIGURATION
# ==================================

st.set_page_config(
    page_title="AI Fake Job Detector",
    page_icon="🔍",
    layout="wide"
)

# ==================================
# WEBSITE DESIGN
# ==================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg,#141e30,#243b55);
    color: orange;
}

h1 {
    color: #00ffff;
    text-align: center;
}

h2, h3 {
    color: #00e6ac;
}

.stButton>button {
    background-color: #00c9a7;
    color: black;
    border-radius: 12px;
    font-weight: bold;
    height: 45px;
}

.stButton>button:hover {
    background-color: #00ffff;
}

div[data-testid="stMetric"] {
    background-color: #243b55;
    padding: 15px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# ==================================
# HEADER
# ==================================

st.title("🔍 AI BASED FAKE JOB DETECTION")
st.subheader("🛡️ Detect Fake Job Postings Using Machine Learning")

st.markdown("---")

# ==================================
# CREATE 200 DATASETS
# ==================================

@st.cache_data
def create_dataset():

    real_jobs = [
        "Software Developer at ABC Technologies. Apply through official company website.",
        "Data Analyst required. Skills: Python, SQL and Excel. Interview process included.",
        "Web Developer vacancy. Salary based on experience. Submit your resume.",
        "Python Developer needed. BCA or MCA qualification preferred.",
        "HR Executive required. Minimum two years of experience.",
        "Machine Learning Engineer. Knowledge of Python and TensorFlow required.",
        "Digital Marketing Executive. Apply through company career portal.",
        "Business Analyst needed. Strong analytical skills required.",
        "Frontend Developer. Knowledge of HTML, CSS and JavaScript.",
        "Backend Developer. Experience with Django and databases preferred."
    ]

    fake_jobs = [
        "Earn 50000 daily without working. No experience required. Pay registration fee.",
        "Guaranteed job! Pay 2000 registration charges immediately.",
        "Work from home and earn unlimited money. No interview required.",
        "Congratulations! You are selected without any interview. Send bank details.",
        "Earn 1 lakh per week. No skills needed. Pay security deposit.",
        "Instant government job. Guaranteed selection. Contact on WhatsApp.",
        "Get rich quickly. Pay processing fee to confirm your job.",
        "100% job guarantee. No qualification needed. Deposit money now.",
        "Urgent hiring! Send OTP and personal banking information.",
        "Earn huge salary without experience. Pay training charges first."
    ]

    data = []

    # Generate 100 real jobs
    for i in range(100):
        data.append({
            "Job_ID": i + 1,
            "Job_Title": "Professional Job",
            "Company": f"Company_{i+1}",
            "Description": real_jobs[i % 10],
            "Category": "Real"
        })

    # Generate 100 fake jobs
    for i in range(100):
        data.append({
            "Job_ID": i + 101,
            "Job_Title": "Urgent Hiring",
            "Company": f"Unknown_{i+1}",
            "Description": fake_jobs[i % 10],
            "Category": "Fake"
        })

    df = pd.DataFrame(data)

    return df.sample(frac=1, random_state=42).reset_index(drop=True)


df = create_dataset()

# ==================================
# MACHINE LEARNING MODEL
# ==================================

df["Text"] = (
    df["Job_Title"] + " " +
    df["Company"] + " " +
    df["Description"]
)

X = df["Text"]
y = df["Category"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20,
    random_state=42, stratify=y
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

model.fit(X_train, y_train)

accuracy = accuracy_score(
    y_test, model.predict(X_test)
)

# ==================================
# SIDEBAR
# ==================================

st.sidebar.markdown("""
<div style="text-align:center;padding:15px">

<h1 style="color:white">🛡️</h1>

<h2 style="color:white">JOB GUARD</h2>

<p style="color:#cbd5e1">AI Detection System</p>

<hr>

<h3 style="color:white">👤 Admin User</h3>

<p style="color:#cbd5e1">admin@gmail.com</p>

</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "📌 Navigation",
    [
        "🏠 Home",
        "🔍 Job Detection",
        "📊 Dashboard",
        "📁 Dataset"
    ]
)
# ==================================
# HOME PAGE
# ==================================

if page == "🏠 Home":

    # PAGE DESIGN
    st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg,#eef2ff,#dbeafe);
    }

    [data-testid="stMetric"] {
        background: white;
        padding: 20px;
        border-radius: 15px;
        border-top: 4px solid #2563eb;
        box-shadow: 0 5px 15px #0002;
    }

    [data-testid="stMetricValue"] {
        color: #1d4ed8;
    }

    </style>
    """, unsafe_allow_html=True)

    # HERO SECTION
    st.title("🛡️ AI JOB GUARD")

    st.subheader("Smart Fake Job Detection System")

    st.info(
        "🤖 AI Powered Employment Security | "
        "Protect Your Career | Detect Job Scams"
    )

    st.write(
        "An intelligent Machine Learning application "
        "designed to identify potentially fraudulent "
        "job advertisements."
    )

    st.markdown("---")

    # STATISTICS
    st.header("📊 PLATFORM OVERVIEW")

    c1,c2,c3,c4 = st.columns(4)

    c1.metric("📁 Total Jobs", "200")
    c2.metric("✅ Real Jobs", "100")
    c3.metric("🚨 Fake Jobs", "100")
    c4.metric("🤖 Technology", "AI/ML")

    st.markdown("---")

    # ABOUT PROJECT
    st.header("💡 ABOUT THE PLATFORM")

    st.write("""
    AI Job Guard is an AI-based Fake Job Detection System
    developed using Python and Machine Learning.

    It uses TF-IDF for text feature extraction and
    Logistic Regression for job classification.

    The system analyzes job descriptions and predicts
    whether a job posting is REAL or FAKE.
    """)

    st.markdown("---")

    # KEY FEATURES
    st.header("🚀 CORE FEATURES")

    f1,f2,f3 = st.columns(3)

    with f1:
        st.info("🤖 AI DETECTION")
        st.write("Machine Learning based job classification.")

    with f2:
        st.info("⚡ INSTANT RESULTS")
        st.write("Get job prediction within seconds.")

    with f3:
        st.info("📊 ANALYTICS")
        st.write("Visualize detection results using graphs.")

    f4,f5,f6 = st.columns(3)

    with f4:
        st.info("🛡️ FRAUD AWARENESS")
        st.write("Identify suspicious job advertisements.")

    with f5:
        st.info("📁 DATASET")
        st.write("Explore and download job datasets.")

    with f6:
        st.info("📈 PERFORMANCE")
        st.write("Analyze accuracy and model performance.")

    st.markdown("---")

    # HOW IT WORKS
    st.header("⚙️ HOW IT WORKS")

    a,b,c = st.columns(3)

    with a:
        st.success("01 📝")
        st.subheader("Enter Job Details")
        st.write("Enter job title, company and description.")

    with b:
        st.warning("02 🧠")
        st.subheader("AI Analysis")
        st.write("The ML model analyzes the job description.")

    with c:
        st.success("03 🎯")
        st.subheader("Get Prediction")
        st.write("Receive REAL or FAKE classification.")

    st.markdown("---")

    # CALL TO ACTION
    st.header("🛡️ YOUR CAREER, YOUR SECURITY!")

    st.write(
        "Verify job advertisements before sharing "
        "personal information or making payments."
    )

    st.success("🚀 Stay Alert. Stay Safe. Apply Smart!")

    st.markdown("---")

    # FOOTER
    st.caption(
        "🛡️ AI JOB GUARD | AI-Based Fake Job Detection System"
    )

    st.caption(
        "Developed using Python | Streamlit | "
        "Scikit-learn | Machine Learning"
    )

    st.caption("© 2026 AI Job Guard | Academic Project")
# ==================================
# JOB DETECTION PAGE
# ==================================

elif page == "🔍 Job Detection":

    st.title("🔍 AI Job Detection")
    st.caption("Analyze job postings using Artificial Intelligence to identify potentially fraudulent opportunities.")
    st.divider()

    st.subheader("📋 Enter Job Details")

    with st.container(border=True):

        col1, col2 = st.columns(2)

        with col1:
            job_title = st.text_input(
                "Job Title",
                placeholder="e.g. Python Developer"
            )

        with col2:
            company = st.text_input(
                "Company Name",
                placeholder="e.g. ABC Technologies"
            )

        location = st.text_input(
            "Job Location",
            placeholder="e.g. Kolkata, India"
        )

        description = st.text_area(
            "Job Description",
            placeholder="Paste the complete job description here...",
            height=180
        )

        detect = st.button(
            "🔍 Analyze Job Posting",
            use_container_width=True,
            type="primary"
        )

    if detect:

        if not job_title or not company or not description:
            st.warning("⚠️ Please fill in all required fields.")

        else:
            job_text = job_title + " " + company + " " + description

            prediction = model.predict([job_text])[0]
            probability = model.predict_proba([job_text])[0]
            confidence = max(probability) * 100

            st.divider()
            st.subheader("📊 Analysis Results")

            col1, col2 = st.columns(2)

            with col1:
                if prediction == "Fake":
                    st.error("🚨 FAKE JOB DETECTED")
                    st.write("This posting has suspicious characteristics.")
                    st.snow()
                else:
                    st.success("✅ JOB APPEARS GENUINE")
                    st.write("No suspicious pattern was detected by the model.")
                    st.balloons()

            with col2:
                st.metric("Model Confidence", f"{confidence:.2f}%")
                st.progress(int(confidence))

            st.subheader("📈 Prediction Probability")

            result_df = pd.DataFrame({
                "Category": ["Fake Job", "Genuine Job"],
                "Probability": [
                    probability[list(model.classes_).index("Fake")] * 100,
                    probability[list(model.classes_).index("Real")] * 100
                ]
            })

            st.bar_chart(
                result_df.set_index("Category")
            )

            st.info(
                "💡 Note: This is an AI-based prediction, not a guarantee. "
                "Always verify the company, recruiter, and job details independently."
            )

    st.divider()

    st.subheader("🛡️ Job Safety Checklist")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.info("🔎 Verify the company website.")

    with c2:
        st.warning("💳 Never pay money for a job offer.")

    with c3:
        st.success("📧 Check the recruiter's email address.")
# ==================================
# DASHBOARD PAGE
# ==================================

elif page == "📊 Dashboard":

    # Dashboard CSS
    st.markdown("""
    <style>

    .stApp {
        background: #e9edf5;
    }

    h1, h2, h3, p, label {
        color: #172b4d;
    }

    div[data-testid="stMetric"] {
        background: white;
        padding: 22px;
        border-radius: 12px;
        box-shadow: 0 4px 12px #00000018;
        border-bottom: 4px solid #f4a623;
    }

    div[data-testid="stMetricValue"] {
        color: #173b65 !important;
        font-size: 32px;
        font-weight: bold;
    }

    div[data-testid="stMetricLabel"] {
        color: #344563 !important;
    }

    </style>
    """, unsafe_allow_html=True)

    # Dashboard Header
    st.markdown("""
    <h1 style='color:#173b65'>
    🛡️ AI Fake Job Detection Dashboard
    </h1>
    <p style='color:#526477'>
    Welcome to your intelligent job monitoring system.
    </p>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # TOP METRIC CARDS

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("📁 Total Jobs", "200")
    c2.metric("✅ Real Jobs", "100")
    c3.metric("🚨 Fake Jobs", "100")
    c4.metric("🎯 Accuracy", f"{accuracy*100:.2f}%")

    st.markdown("<br>", unsafe_allow_html=True)

    # MAIN DASHBOARD

    left, right = st.columns([2, 1])

    # BAR GRAPH
    with left:

        st.markdown("### 📊 Job Detection Results")

        fig, ax = plt.subplots(figsize=(8, 3))

        categories = ["Real Jobs", "Fake Jobs"]
        counts = [100, 100]

        ax.bar(
            categories,
            counts,
            color=["#173b65", "#f4a623"],
            width=0.5
        )

        ax.set_ylabel("Number of Jobs")
        ax.set_title("Real vs Fake Job Postings")
        ax.set_facecolor("white")
        fig.patch.set_facecolor("white")

        st.pyplot(fig)
        plt.close(fig)

    # DONUT CHART
    with right:

        st.markdown("### 🥧 Job Distribution")

        fig, ax = plt.subplots(figsize=(4, 3))

        ax.pie(
            [100, 100],
            labels=["Real", "Fake"],
            colors=["#173b65", "#f4a623"],
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={"width": 0.4}
        )

        fig.patch.set_facecolor("white")

        st.pyplot(fig)
        plt.close(fig)

    st.markdown("---")

    # BOTTOM SECTION

    col1, col2 = st.columns([2, 1])

    # AREA GRAPH
    with col1:

        st.markdown("### 📈 AI Prediction Confidence")

        confidence = model.predict_proba(X_test).max(axis=1)

        confidence = np.sort(confidence) * 100

        fig, ax = plt.subplots(figsize=(8, 3))

        ax.fill_between(
            range(len(confidence)),
            confidence,
            color="#f4a623",
            alpha=0.5
        )

        ax.plot(
            confidence,
            color="#173b65",
            linewidth=2
        )

        ax.set_xlabel("Test Job Samples")
        ax.set_ylabel("Confidence (%)")
        ax.set_title("Prediction Confidence Trend")

        fig.patch.set_facecolor("white")

        st.pyplot(fig)
        plt.close(fig)

    # MODEL INFORMATION
    with col2:

        st.markdown("### 🛡️ Model Information")

        st.success("🤖 Model: Logistic Regression")

        st.info("📚 Features: TF-IDF")

        st.warning("📁 Dataset: 200 Jobs")

        st.write("### 🎯 Performance")

        predictions = model.predict(X_test)

        from sklearn.metrics import precision_score, recall_score

        st.write(
            "Precision:",
            round(precision_score(
                y_test, predictions,
                pos_label="Fake"
            ) * 100, 2), "%"
        )

        st.write(
            "Recall:",
            round(recall_score(
                y_test, predictions,
                pos_label="Fake"
            ) * 100, 2), "%"
        )

    st.markdown("---")

    st.markdown("""
    <center>
    <h4 style='color:#173b65'>
    🛡️ AI Fake Job Detection System
    </h4>
    <p style='color:#526477'>
    Developed using Python | Streamlit | Machine Learning 🤖
    </p>
    </center>
    """, unsafe_allow_html=True)
# ==================================
# DATASET PAGE
# ==================================

elif page == "📁 Dataset":

    st.header("📂 Dataset Information")

    st.write("Total Dataset: 200 Job Postings")

    st.dataframe(df.drop(columns=["Text"]))

    st.subheader("📥 Download Dataset")

    csv = df.drop(columns=["Text"]).to_csv(index=False)

    st.download_button(
        "⬇️ Download CSV Dataset",
        csv,
        "fake_job_dataset.csv",
        "text/csv"
    )

# ==================================
# FOOTER
# ==================================

st.markdown("""
<style>

/* Professional Dark Gradient Background */
.stApp {
    background: linear-gradient(
        135deg,
        #172554 0%,
        #26365f 35%,
        #29364b 70%,
        #134e4a 100%
    );
    color: #f8fafc;
}

/* Main Content */
[data-testid="stMain"] {
    background: transparent;
}

/* Headings */
h1, h2, h3 {
    color: #ffffff !important;
    font-weight: 700;
}

/* Normal Text */
p, label, span {
    color: #e2e8f0;
}

/* Metric Cards */
div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.08);
    padding: 20px;
    border-radius: 14px;
    border: 1px solid rgba(255, 255, 255, 0.15);
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.15);
}

/* Metric Values */
div[data-testid="stMetricValue"] {
    color: #67e8f9 !important;
    font-size: 32px !important;
    font-weight: bold;
}

/* Input Fields */
.stTextInput input,
.stTextArea textarea {
    background-color: #f8fafc !important;
    color: #111827 !important;
    border-radius: 9px;
    border: 1px solid #94a3b8;
}

/* Buttons */
.stButton > button {
    background: #2563eb;
    color: white !important;
    border: 1px solid #60a5fa;
    border-radius: 9px;
    font-weight: 600;
    padding: 10px 20px;
}

.stButton > button:hover {
    background: #1d4ed8;
    border-color: #93c5fd;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #172554;
}

/* Cards and Containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255, 255, 255, 0.045);
    border-radius: 14px;
    border-color: rgba(255, 255, 255, 0.15);
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)