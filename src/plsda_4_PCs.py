import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, recall_score, accuracy_score

# ============================================================
# ALGORITHM: PLS-DA (4 LATENT VARIABLES) - HIGH SENSITIVITY
# ============================================================

def run_plsda_4_comp_analysis():
    # 1. Path Handling
    possible_paths = ['data/Embelia_UV.csv', '../data/Embelia_UV.csv', 'Embelia_UV.csv']
    data_file = next((p for p in possible_paths if os.path.exists(p)), None)
    
    if data_file is None:
        print("Error: Could not find Embelia_UV.csv")
        return
    
    df = pd.read_csv(data_file)
    X = df.iloc[:, 1:].values
    y_raw = df.iloc[:, 0].values
    y_numeric = np.where(y_raw == 'Embelia ribes', 0, 1)

    # 2. Pre-processing
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. PLS-DA Configuration (4 Components)
    # This adds a 4th dimension to the "Decision Space"
    n_comp = 4
    model = PLSRegression(n_components=n_comp)
    model.fit(X_scaled, y_numeric)

    # 4. Predictions & Metrics
    raw_preds = model.predict(X_scaled).flatten()
    binary_preds = (raw_preds > 0.5).astype(int)

    f1 = f1_score(y_numeric, binary_preds)
    recall = recall_score(y_numeric, binary_preds)
    accuracy = accuracy_score(y_numeric, binary_preds)

    print(f"\n--- SENSITIVITY TEST: PLSDA_{n_comp}_COMPONENTS ---")
    print(f"Accuracy: {accuracy:.2f} | F1: {f1:.2f} | Recall: {recall:.2f}")

    # 5. Generate High-Sensitivity Reports
    for i in range(len(df)):
        sample_id = i + 1
        raw_val = raw_preds[i]
        
        # Match % Calculation (Distance from 0.0)
        match_pct = (1 - abs(raw_val)) * 100
        match_pct = max(0, min(100, match_pct)) 
        
        verdict = "PASS" if binary_preds[i] == 0 else "FAIL"
        
        report_name = f"Report_PLSDA_4C_Sample_{sample_id}.txt"
        with open(report_name, "w") as f:
            f.write(f"""
==================================================
BHIDE FOUNDATION: HIGH-SENSITIVITY ANALYSIS
==================================================
METHOD          : PLS-DA (4 Components)
SAMPLE ID       : UV-SENS-00{sample_id}
--------------------------------------------------
VERDICT         : {verdict}
MATCH CONFIDENCE: {match_pct:.4f}%
--------------------------------------------------
QUALITY METRICS (4-DIMENSIONAL):
- F1-Score      : {f1:.2f}
- Recall Rate   : {recall:.2f}
- Detection Acc : {accuracy * 100:.1f}%

REMARK: This model uses 4 Latent Variables to detect 
trace-level chemical variations.
==================================================
""")

    # 6. Visualization: 4-Component Score Map
    X_scores = model.x_scores_
    plt.figure(figsize=(10, 6))
    plt.scatter(X_scores[y_numeric==0, 0], X_scores[y_numeric==0, 1], c='green', label='Authentic', s=150, edgecolors='k')
    plt.scatter(X_scores[y_numeric==1, 0], X_scores[y_numeric==1, 1], c='red', marker='s', label='Adulterant', s=150, edgecolors='k')
    
    plt.title(f"High-Sensitivity PLS-DA Map ({n_comp} Components)")
    plt.xlabel("Latent Variable 1")
    plt.ylabel("Latent Variable 2")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("Plot_PLSDA_4_Components.png")
    plt.close()

    print(f"[SUCCESS] 4-Component reports and graph generated.")

if __name__ == "__main__":
    run_plsda_4_comp_analysis()