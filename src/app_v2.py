import streamlit as st
import pandas as pd
import numpy as np
import datetime
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from fpdf import FPDF
import io
import os
import time

# ============================================================
# 1. ANALYTICAL & METRICS ENGINE
# ============================================================

def calculate_model_metrics(X_auth, X_adul):
    """Calculates Model Reliability using the Library data itself."""
    y_true = [1] * len(X_auth) + [0] * len(X_adul)
    y_pred = []
    X_all = np.vstack([X_auth, X_adul])
    
    for i in range(len(X_all)):
        sample = X_all[i]
        others_auth = np.delete(X_auth, i, axis=0) if i < len(X_auth) else X_auth
        others_adul = np.delete(X_adul, i - len(X_auth), axis=0) if i >= len(X_auth) else X_adul
        _, is_auth = authenticate_sample(sample, others_auth, others_adul)
        y_pred.append(1 if is_auth else 0)
        
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0)
    }

def authenticate_sample(sample, X_auth, X_adul):
    d_sample = np.diff(sample)
    d_auth = np.diff(X_auth)
    d_adul = np.diff(X_adul)
    
    sims_auth = [np.dot(d_sample, a) / (np.linalg.norm(d_sample) * np.linalg.norm(a) + 1e-9) for a in d_auth]
    sims_adul = [np.dot(d_sample, a) / (np.linalg.norm(d_sample) * np.linalg.norm(a) + 1e-9) for a in d_adul]
    
    max_sim_auth = max(sims_auth) if sims_auth else 0
    max_sim_adul = max(sims_adul) if sims_adul else 0
    
    is_authentic = (max_sim_auth > 0.88) and (max_sim_auth >= max_sim_adul)
    return round(max_sim_auth * 100, 2), is_authentic

# ============================================================
# 2. PDF REPORTING
# ============================================================

class QC_Report(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'Botanical Quality Control: Technical Authentication Report', 0, 1, 'C')
        self.ln(5)

def create_pdf(res_df, metrics):
    pdf = QC_Report()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, f"Date of Analysis: {datetime.date.today()}", ln=True)
    
    pdf.ln(5)
    pdf.cell(0, 10, "1. Model Validation Metrics (Library Reliability)", ln=True)
    pdf.set_font("Arial", '', 10)
    for k, v in metrics.items():
        pdf.cell(0, 8, f"{k}: {round(v*100, 2)}%", ln=True)
    
    pdf.ln(5)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, "2. Multivariate PCA Mapping", ln=True)
    if os.path.exists("chart.png"):
        # Explicit type PNG to avoid startswith error
        pdf.image("chart.png", x=15, w=180)
    
    pdf.add_page()
    pdf.cell(0, 10, "3. Analytical Summary Table", ln=True)
    pdf.ln(5)
    pdf.set_font("Arial", 'B', 10)
    pdf.set_fill_color(240, 240, 240)
    pdf.cell(85, 10, "Sample Description", 1, 0, 'C', True)
    pdf.cell(40, 10, "Match Score", 1, 0, 'C', True)
    pdf.cell(45, 10, "Result", 1, 1, 'C', True)
    
    pdf.set_font("Arial", '', 9)
    for _, row in res_df.iterrows():
        pdf.cell(85, 10, str(row['Sample ID'])[:42], 1)
        pdf.cell(40, 10, str(row['Fingerprint Match']), 1, 0, 'C')
        if row['Decision'] == "AUTHENTIC":
            pdf.set_text_color(0, 128, 0)
        else:
            pdf.set_text_color(255, 0, 0)
        pdf.cell(45, 10, str(row['Decision']), 1, 1, 'C')
        pdf.set_text_color(0, 0, 0)
    
    return pdf.output(dest='S').encode('latin-1')

# ============================================================
# 3. STREAMLIT INTERFACE (UI RESTRICTION LOGIC)
# ============================================================

st.set_page_config(page_title="Herbal QC", layout="wide")
st.title("🌿 Botanical Fingerprinting & Authentication")

# CALLBACK: Disables the download button when files change
def reset_report_state():
    if 'pdf_report' in st.session_state:
        del st.session_state['pdf_report']

with st.sidebar:
    st.header("Upload Files")
    # Added on_change to force re-generation
    train_f = st.file_uploader("Library Standards CSV", type="csv", on_change=reset_report_state)
    test_f = st.file_uploader("Test Samples CSV", type="csv", on_change=reset_report_state)

if train_f and test_f:
    df_train = pd.read_csv(train_f)
    df_test = pd.read_csv(test_f)
    
    t_vals = set([int(c) for c in df_train.columns[1:] if str(c).isdigit()])
    s_vals = set([int(c) for c in df_test.columns[1:] if str(c).isdigit()])
    common_cols = [str(c) for c in sorted(list(t_vals.intersection(s_vals)))]
    
    is_auth_mask = df_train.iloc[:, 0].str.contains('ribes|Rohini|Rauwolfia', case=False)
    X_auth = df_train[is_auth_mask][common_cols].values
    X_adul = df_train[~is_auth_mask][common_cols].values
    X_test = df_test[common_cols].values
    
    # Analysis
    results = []
    for i in range(len(df_test)):
        score, is_auth = authenticate_sample(X_test[i], X_auth, X_adul)
        results.append({
            "Sample ID": df_test.iloc[i, 0],
            "Fingerprint Match": f"{score}%",
            "Decision": "AUTHENTIC" if is_auth else "NON-AUTHENTIC"
        })
    res_df = pd.DataFrame(results)

    # Show Table
    st.subheader("📋 Quality Control Results")
    st.dataframe(res_df, use_container_width=True, hide_index=True)
    st.divider()

    # Pre-calculate Model Performance
    model_metrics = calculate_model_metrics(X_auth, X_adul)

    # Background Plot
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(df_train[common_cols].values)
    pca = PCA(n_components=2)
    X_tr_pca = pca.fit_transform(X_tr_sc)
    X_ts_pca = pca.transform(scaler.transform(X_test))
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(X_tr_pca[is_auth_mask, 0], X_tr_pca[is_auth_mask, 1], c='#27ae60', label='Authentic Standard', alpha=0.5)
    ax.scatter(X_tr_pca[~is_auth_mask, 0], X_tr_pca[~is_auth_mask, 1], c='#c0392b', label='Adulterant Standard', alpha=0.5)
    ax.scatter(X_ts_pca[:, 0], X_ts_pca[:, 1], c='#2980b9', marker='X', s=120, label='Test Samples')
    ax.set_title("Spectral Variance Projection (PCA)")
    ax.legend()
    plt.savefig("chart.png", dpi=300)
    plt.close(fig)

    # Report Buttons
    if st.button("Generate Technical Report"):
        with st.spinner("Calculating performance metrics and compiling report..."):
            time.sleep(1)
            try:
                # PDF creation logic is silent (no print/None outputs)
                pdf_data = create_pdf(res_df, model_metrics)
                st.session_state['pdf_report'] = pdf_data
                st.success("Report generated successfully!")
            except Exception as e:
                st.error(f"Error: {e}")

    # The Download button only appears if 'pdf_report' is in session_state
    if 'pdf_report' in st.session_state:
        st.download_button(
            label="📥 Download PDF Report",
            data=st.session_state['pdf_report'],
            file_name="Authentication_Report.pdf",
            mime="application/pdf"
        )
else:
    # Cleanup state if files are removed
    reset_report_state()
    st.info("👋 Welcome. Please upload your Library and Test CSV files in the sidebar.")