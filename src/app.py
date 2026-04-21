import streamlit as st
import pandas as pd
import numpy as np
import datetime
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.decomposition import PCA
from fpdf import FPDF
import io

# ============================================================
# 1. CORE ANALYTICAL FUNCTIONS
# ============================================================

def calculate_vip(model):
    t, w, q = model.x_scores_, model.x_weights_, model.y_loadings_
    p, h = w.shape
    vips = np.zeros(p)
    s = np.diag(t.T @ t @ q.T @ q)
    total_s = np.sum(s)
    for i in range(p):
        weight = np.array([(w[i, j] / np.linalg.norm(w[:, j]))**2 for j in range(h)])
        vips[i] = np.sqrt(p * np.dot(s, weight) / total_s)
    return vips

def get_closest_columns(train_cols, test_cols):
    matched_cols = []
    test_cols_list = list(test_cols)
    for col in train_cols:
        try:
            train_val = float(col)
            test_vals = np.array([float(c) for c in test_cols_list])
            closest_idx = np.abs(test_vals - train_val).argmin()
            matched_cols.append(test_cols_list[closest_idx])
        except ValueError: continue
    return matched_cols

# ============================================================
# 2. PDF GENERATOR (RE-BUILT FOR STABILITY)
# ============================================================

class QC_Report(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'Herbal Quality Control: Technical Authentication Report', 0, 1, 'C')
        self.ln(5)

def create_pdf(res_df, metrics, plot_img_bytes):
    pdf = QC_Report()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    # PAGE 1: Metrics & Graph
    pdf.add_page()
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, f"Analysis Date: {datetime.date.today()}", ln=True)
    pdf.ln(5)
    
    # 1. Validation Table
    pdf.set_fill_color(230, 230, 230)
    pdf.cell(0, 10, "1. Internal Model Validation (LOOCV)", ln=True, fill=True)
    pdf.set_font("Arial", '', 11)
    pdf.cell(0, 8, f"- Accuracy: {metrics['acc']:.2f}%", ln=True)
    pdf.cell(0, 8, f"- Precision (Authenticity): {metrics['prec']:.2f}", ln=True)
    pdf.cell(0, 8, f"- Recall (Sensitivity): {metrics['rec']:.2f}", ln=True)
    pdf.cell(0, 8, f"- F1-Score: {metrics['f1']:.2f}", ln=True)
    pdf.ln(10)

    # 2. Graph
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, "2. Spectral Mapping Projection (PCA)", ln=True, fill=True)
    
    # Save plot bytes to a persistent file for the PDF engine to grab
    with open("report_chart.png", "wb") as f:
        f.write(plot_img_bytes)
    pdf.image("report_chart.png", x=15, w=180)
    
    # PAGE 2: Results Table
    pdf.add_page()
    pdf.cell(0, 10, "3. Table 9: Final Sample Population Results", ln=True, fill=True)
    pdf.ln(5)
    
    # Table Header
    pdf.set_font("Arial", 'B', 10)
    pdf.cell(80, 10, "Sample ID", 1, 0, 'C', True)
    pdf.cell(40, 10, "Match Score", 1, 0, 'C', True)
    pdf.cell(60, 10, "Final Decision", 1, 1, 'C', True)
    
    # Table Rows
    pdf.set_font("Arial", '', 9)
    for _, row in res_df.iterrows():
        # Text clipping to prevent overlap
        name = str(row['Sample ID'])[:40]
        pdf.cell(80, 10, name, 1)
        pdf.cell(40, 10, str(row['Match Score']), 1, 0, 'C')
        
        # Color coding for decisions
        if row['Decision'] == "AUTHENTIC":
            pdf.set_text_color(0, 128, 0)
        else:
            pdf.set_text_color(255, 0, 0)
            
        pdf.cell(60, 10, str(row['Decision']), 1, 1, 'C')
        pdf.set_text_color(0, 0, 0)
        
    return pdf.output(dest='S').encode('latin-1')

# ============================================================
# 3. STREAMLIT UI
# ============================================================

st.set_page_config(page_title="Herbal QC AI", layout="wide")
st.title("🌿 Automated Spectral QC Dashboard")

# PERSISTENT SESSION STATE
if 'final_report' not in st.session_state:
    st.session_state.final_report = None

with st.sidebar:
    st.header("Upload Files")
    train_f = st.file_uploader("Upload Training Library (Embelia)", type="csv")
    test_f = st.file_uploader("Upload Unknown Samples (Terminalia)", type="csv")

if train_f:
    df_train = pd.read_csv(train_f)
    # Binary Labeling: Embelia=0, Others=1
    y_train = np.where(df_train.iloc[:, 0].str.contains('ribes', case=False), 0, 1)
    X_train_raw = df_train.iloc[:, 1:]
    
    # 1. TRAIN MODELS
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    
    # VIP Selection
    pls_sel = PLSRegression(n_components=2).fit(X_train_scaled, y_train)
    vips = calculate_vip(pls_sel)
    imp_idx = np.where(vips >= 1.0)[0]
    imp_wav_names = X_train_raw.columns[imp_idx].tolist()
    X_train_final = X_train_scaled[:, imp_idx]

    # LOOCV Accuracy
    loo = LeaveOneOut(); preds = []
    for tr, ts in loo.split(X_train_final):
        m = PLSRegression(n_components=2).fit(X_train_final[tr], y_train[tr])
        preds.append(1 if m.predict(X_train_final[ts])[0] > 0.5 else 0)
    
    metrics = {
        'acc': accuracy_score(y_train, preds)*100, 
        'prec': precision_score(y_train, preds, zero_division=0),
        'rec': recall_score(y_train, preds, zero_division=0), 
        'f1': f1_score(y_train, preds, zero_division=0)
    }
    
    st.sidebar.success(f"Library Active: {metrics['acc']:.1f}% Accurate")

    if test_f:
        df_test = pd.read_csv(test_f)
        matched_cols = get_closest_columns(imp_wav_names, df_test.columns[1:])
        X_test_raw = df_test[matched_cols]
        
        # 2. APPLY RIGID SCALING
        t_mean = scaler.mean_[imp_idx]
        t_std = scaler.scale_[imp_idx]
        X_test_final = (X_test_raw - t_mean) / t_std
        
        # 3. COMPUTE DISTANCE (THE TERMINALIA FIX)
        # We find the 'center' of the Authentic library. 
        # If Terminalia is too far from this center, it is rejected regardless of model score.
        auth_center = X_train_final[y_train == 0].mean(axis=0)
        distances = np.linalg.norm(X_test_final - auth_center, axis=1)
        max_allowed_dist = np.percentile(np.linalg.norm(X_train_final[y_train == 0] - auth_center, axis=1), 95) * 2.5
        
        # 4. PREDICT
        f_pls = PLSRegression(n_components=2).fit(X_train_final, y_train)
        f_svm = SVC(kernel='linear', probability=True).fit(X_train_final, y_train)
        
        pls_scores = f_pls.predict(X_test_final).flatten()
        svm_preds = f_svm.predict(X_test_final)
        
        res_list = []
        for i in range(len(df_test)):
            match_pct = round(max(0, min(100, (1 - abs(pls_scores[i])) * 100)), 2)
            
            # CONSENSUS LOGIC (Ultra-Strict)
            # Must pass PLS, must pass SVM, and must be within the statistical distance limit
            is_auth = (pls_scores[i] < 0.15) and (svm_preds[i] == 0) and (distances[i] < max_allowed_dist)
            
            dec = "AUTHENTIC" if is_auth else "NON-AUTHENTIC"
            res_list.append({"Sample ID": df_test.iloc[i,0], "Match Score": f"{match_pct}%", "Decision": dec})
        
        res_df = pd.DataFrame(res_list)
        st.subheader("Classification Summary")
        st.dataframe(res_df, use_container_width=True)
        
        # 5. GRAPH GENERATION (Inside the logic flow)
        plt.clf()
        pca = PCA(n_components=2)
        X_tr_pca = pca.fit_transform(X_train_final)
        X_ts_pca = pca.transform(X_test_final)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.scatter(X_tr_pca[y_train==0, 0], X_tr_pca[y_train==0, 1], c='green', label='Embelia Library', alpha=0.5)
        ax.scatter(X_tr_pca[y_train==1, 0], X_tr_pca[y_train==1, 1], c='red', label='Adulterant Library', alpha=0.5)
        ax.scatter(X_ts_pca[:, 0], X_ts_pca[:, 1], c='blue', marker='X', s=100, label='Current Test Samples')
        ax.legend(); ax.set_title("Spectral Space Fingerprinting")
        
        plot_buf = io.BytesIO()
        plt.savefig(plot_buf, format='png', dpi=300)
        plot_bytes = plot_buf.getvalue()
        plt.close(fig)

        # 6. REPORT DOWNLOAD
        st.divider()
        if st.button("🚀 Finalize & Prepare QC Report"):
            with st.spinner("Locking data and building report..."):
                pdf_bytes = create_pdf(res_df, metrics, plot_bytes)
                st.session_state.final_report = pdf_bytes
            st.success("Report is ready for download.")

        if st.session_state.final_report:
            st.download_button(
                label="📥 Download Full Technical PDF Report",
                data=st.session_state.final_report,
                file_name=f"QC_Authentication_Report_{datetime.date.today()}.pdf",
                mime="application/pdf"
            )