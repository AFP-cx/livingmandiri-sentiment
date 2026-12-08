import streamlit as st

st.set_page_config(
    page_title="Living Mandiri | Sentiment Analysis",
    page_icon="📊",
    layout="wide"
)

# ---------- STYLE ----------
st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}
[data-testid="stSidebar"] {
    background-color: #111827;
}
[data-testid="stSidebar"] * {
    color: #f9fafb;
}
.hero {
    background: linear-gradient(120deg, #172554, #1d4ed8);
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 24px;
}
.hero h1 {
    color: white;
    margin-bottom: 8px;
}
.hero p {
    color: #dbeafe;
}
.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
    min-height: 125px;
}
.metric-label {
    color: #64748b;
    font-size: 14px;
}
.metric-value {
    color: #0f172a;
    font-size: 27px;
    font-weight: 700;
    margin-top: 8px;
}
.metric-note {
    color: #64748b;
    font-size: 12px;
}
.section-card {
    background: white;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
.status {
    background: #fff7ed;
    color: #9a3412;
    padding: 12px;
    border-radius: 9px;
}
</style>
""", unsafe_allow_html=True)

# ---------- SIDEBAR ----------
with st.sidebar:
    st.title("📊 Living Mandiri")
    st.caption("Sentiment Analysis System")
    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "Overview",
            "Dataset",
            "Model Comparison",
            "Evaluation",
            "Sentiment Prediction"
        ]
    )

    st.divider()
    st.caption("RESEARCH PROJECT")
    st.caption("Random Forest vs XGBoost")
    st.caption("Version 1.0 | Development")

# ---------- HELPERS ----------
def metric_card(label, value, note):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)

def waiting_message(message):
    st.info("⏳ " + message)

# ---------- OVERVIEW ----------
if page == "Overview":
    st.markdown("""
    <div class="hero">
        <h1>Sentiment Analysis Dashboard</h1>
        <p>
        Analisis sentimen ulasan aplikasi Living Mandiri
        menggunakan algoritma Random Forest dan XGBoost.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Research Overview")

    a, b, c, d = st.columns(4)

    with a:
        metric_card("Total Reviews", "600", "Data terkumpul")

    with b:
        metric_card("Sentiment Classes", "2", "Positive & Negative")

    with c:
        metric_card("Algorithms", "2", "RF & XGBoost")

    with d:
        metric_card("Model Status", "Pending", "Menunggu label pakar")

    st.write("")
    st.subheader("Research Progress")

    st.markdown("""
    <div class="section-card">
        <b>Data Collection & Preprocessing</b>
        <p>600 ulasan telah dikumpulkan dan diproses.</p>
        <span style="color:#15803d">● Completed</span>
        <hr>
        <b>Expert Labeling</b>
        <p>Menunggu pelabelan positif dan negatif dari pakar.</p>
        <span style="color:#c2410c">● Waiting</span>
        <hr>
        <b>Model Training</b>
        <p>Random Forest dan XGBoost belum dilatih.</p>
        <span style="color:#64748b">● Not started</span>
        <hr>
        <b>Model Evaluation</b>
        <p>Menunggu hasil eksperimen.</p>
        <span style="color:#64748b">● Not started</span>
    </div>
    """, unsafe_allow_html=True)

# ---------- DATASET ----------
elif page == "Dataset":
    st.title("Dataset Overview")
    st.write("Informasi data ulasan aplikasi Living Mandiri.")

    a, b = st.columns(2)
    with a:
        metric_card("Total Reviews", "600", "Data setelah preprocessing")
    with b:
        metric_card("Labeling", "Pending", "Menunggu validasi pakar")

    st.subheader("Sentiment Distribution")
    waiting_message(
        "Distribusi kelas positif dan negatif belum tersedia. "
        "Grafik akan muncul setelah label pakar diterima."
    )

    st.subheader("Dataset Preview")
    waiting_message(
        "Tabel dataset akan dihubungkan dengan file CSV penelitian."
    )

# ---------- MODEL COMPARISON ----------
elif page == "Model Comparison":
    st.title("Model Comparison")
    st.write("Perbandingan dua algoritma machine learning.")

    a, b = st.columns(2)

    with a:
        st.markdown("### Random Forest")
        st.caption("Ensemble learning berbasis decision trees.")
        waiting_message("Menunggu proses training.")

    with b:
        st.markdown("### XGBoost")
        st.caption("Gradient boosting berbasis decision trees.")
        waiting_message("Menunggu proses training.")

    st.subheader("Performance Comparison")
    waiting_message(
        "Accuracy, Precision, Recall dan F1-Score "
        "akan ditampilkan setelah eksperimen."
    )

# ---------- EVALUATION ----------
elif page == "Evaluation":
    st.title("Model Evaluation")

    st.subheader("Confusion Matrix")
    a, b = st.columns(2)

    with a:
        st.markdown("### Random Forest")
        waiting_message("Confusion matrix belum tersedia.")

    with b:
        st.markdown("### XGBoost")
        waiting_message("Confusion matrix belum tersedia.")

    st.subheader("Classification Report")
    waiting_message("Menunggu hasil evaluasi model.")

# ---------- PREDICTION ----------
elif page == "Sentiment Prediction":
    st.title("Sentiment Prediction")
    st.write("Uji prediksi sentimen dari teks ulasan baru.")

    review = st.text_area(
        "Masukkan ulasan aplikasi Living Mandiri",
        placeholder="Contoh: Aplikasi mudah digunakan dan sangat membantu..."
    )

    st.button(
        "Analyze Sentiment",
        disabled=True,
        help="Prediksi akan diaktifkan setelah model selesai dilatih."
    )

    st.info(
        "Fitur prediksi akan diaktifkan setelah model "
        "hasil penelitian tersedia."
    )

# ---------- FOOTER ----------
st.divider()
st.caption(
    "Living Mandiri Sentiment Analysis | "
    "Research Dashboard | Development Version"
)
