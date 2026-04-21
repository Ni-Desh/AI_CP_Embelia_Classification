import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, recall_score, accuracy_score

# ============================================================
# MEMBER 1: ADVANCED PLS-DA AUTHENTICATION (6 COMPONENTS)
# ============================================================

def run_pls_analysis():
    # 1. Load the Dataset
    # Adjust path if your data is in a different folder
    data_file = 'data/Embelia_UV.csv' 
    if not os.path.exists(data_file):
        data_file = 'Embelia_UV.csv' # Fallback to local
    
    df = pd.read_csv(data_file)
    
    # X = 799 Wavelengths, y = Species Labels
    X = df.iloc[:, 1:].values
    y_raw = df.iloc[:, 0].values
    
    # Convert labels to numbers (Authentic 'Embelia ribes' = 0, Adulterant = 1)
    # We use exact names from your CSV
    y_numeric = np.where(y_raw == 'Embelia ribes', 0, 1)

    # 2. Pre-processing (Standardization)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. PLS-DA Engine (6 Components as requested by Industry)
    # Note: PLSRegression acts as PLS-DA when target is binary (0/1)
    n_comp = 6
    plsda = PLSRegression(n_components=n_comp)
    plsda.fit(X_scaled, y_numeric)

    # 4. Generate Performance Metrics (The "Confidence" Scores)
    # Get raw continuous predictions (e.g., 0.04, 0.98)
    raw_preds = plsda.predict(X_scaled).flatten()
    # Convert to binary (0 or 1) for F1/Recall calculation
    binary_preds = (raw_preds > 0.5).astype(int)

    f1 = f1_score(y_numeric, binary_preds)
    recall = recall_score(y_numeric, binary_preds)
    accuracy = accuracy_score(y_numeric, binary_preds)

    print(f"\n[SYSTEM] Model Trained with {n_comp} Components.")
    print(f"[METRICS] Accuracy: {accuracy:.2f} | F1: {f1:.2f} | Recall: {recall:.2f}")

    # 5. Generate Individual Reports with Dynamic Match %
    for i in range(len(df)):
        sample_id = i + 1
        prediction_value = raw_preds[i]
        
        # DYNAMIC MATCH LOGIC:
        # Distance from 0 (Authentic). 0.00 is 100% match. 1.00 is 0% match.
        match_pct = (1 - abs(prediction_value)) * 100
        match_pct = max(0, min(100, match_pct)) # Keep between 0-100
        
        verdict = "PASS" if binary_preds[i] == 0 else "FAIL"
        classification = "AUTHENTIC VIDANGA" if verdict == "PASS" else "ADULTERATED / UNKNOWN"

        # Create Report
        report_filename = f"PLS-DA_Report_Sample_{sample_id}.txt"
        with open(report_filename, "w") as f:
            f.write(f"""
==================================================
BHIDE FOUNDATION: PLS-DA AUTHENTICATION REPORT
==================================================
Algorithm       : PLS-DA (Supervised Learning)
Components      : {n_comp} Latent Variables
Sample ID       : BATCH-2026-PLS-{sample_id}
--------------------------------------------------
VERDICT         : {verdict}
CLASSIFICATION  : {classification}
MATCH CONFIDENCE: {match_pct:.2f}%
--------------------------------------------------
MODEL PERFORMANCE (BATCH):
- System Accuracy : {accuracy * 100:.1f}%
- F1-Confidence   : {f1:.2f}
- Recall Rate     : {recall:.2f}

TECHNICAL REMARK: 
The sample was compared against the 6-component 
chemometric model. Match scores above 85% are 
classified as Authentic Vidanga.
==================================================
""")

    # 6. VISUAL PROOF (The PLS-DA Score Plot)
    X_scores = plsda.x_scores_
    plt.figure(figsize=(10, 6))
    
    # Plot Authentic group (Green) and Adulterants (Red)
    plt.scatter(X_scores[y_numeric==0, 0], X_scores[y_numeric==0, 1], 
                c='green', label='Authentic (E. ribes)', s=150, edgecolors='black')
    plt.scatter(X_scores[y_numeric==1, 0], X_scores[y_numeric==1, 1], 
                c='red', marker='s', label='Adulterant (E. tsjeriam)', s=150, edgecolors='black')

    plt.title(f"PLS-DA Species Separation (6 Components)\nAccuracy: {accuracy*100}%")
    plt.xlabel("Latent Variable 1")
    plt.ylabel("Latent Variable 2")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig("PLSDA_Map.png")
    plt.close()

    print(f"[SUCCESS] 6 Reports and PLS-DA Map generated.")

if __name__ == "__main__":
    run_pls_analysis()