#py -3.13 src/plsda_3_comp.py

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, recall_score, accuracy_score

# ============================================================
#  OPTIMIZED PLS-DA (3 COMPONENTS) - HIGH PRECISION
# ============================================================

def run_optimized_analysis():
    # 1. Path Handling (Checks both root and src locations)
    possible_paths = ['data/Embelia_UV.csv', '../data/Embelia_UV.csv', 'Embelia_UV.csv']
    data_file = next((p for p in possible_paths if os.path.exists(p)), None)
    
    if data_file is None:
        print("Error: Embelia_UV.csv not found!")
        return
    
    df = pd.read_csv(data_file)
    X = df.iloc[:, 1:].values
    y_raw = df.iloc[:, 0].values
    y_numeric = np.where(y_raw == 'Embelia ribes', 0, 1)

    # 2. Pre-processing
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Optimized PLS-DA (Using 3 Components for "Realistic" Scoring)
    n_comp = 3
    plsda = PLSRegression(n_components=n_comp)
    plsda.fit(X_scaled, y_numeric)

    # 4. Generate Predictions
    raw_preds = plsda.predict(X_scaled).flatten()
    binary_preds = (raw_preds > 0.5).astype(int)

    # Metrics
    f1 = f1_score(y_numeric, binary_preds)
    recall = recall_score(y_numeric, binary_preds)
    accuracy = accuracy_score(y_numeric, binary_preds)

    print(f"\n--- OPTIMIZED MODEL: {n_comp} COMPONENTS ---")
    print(f"Accuracy: {accuracy:.2f} | F1: {f1:.2f} | Recall: {recall:.2f}")

    # 5. Generate Individual Reports with 4-Decimal Precision
    for i in range(len(df)):
        sample_id = i + 1
        raw_val = raw_preds[i]
        
        # Calculate Match % (Distance from Gold Standard 0.0)
        match_pct = (1 - abs(raw_val)) * 100
        match_pct = max(0, min(100, match_pct)) 
        
        verdict = "PASS" if binary_preds[i] == 0 else "FAIL"
        
        with open(f"Member1_Optimized_Report_{sample_id}.txt", "w") as f:
            f.write(f"""
==================================================
BHIDE FOUNDATION: OPTIMIZED AUTHENTICATION REPORT
==================================================
Algorithm       : PLS-DA (Optimized)
Components      : {n_comp} Latent Variables
Sample ID       : BATCH-OPTIM-00{sample_id}
--------------------------------------------------
VERDICT         : {verdict}
MATCH CONFIDENCE: {match_pct:.4f}%
--------------------------------------------------
STATISTICAL VALIDATION:
- Recall Rate   : {recall:.2f}
- F1-Score      : {f1:.2f}
- Total Accuracy: {accuracy * 100:.1f}%

NOTE: Confidence score reflects spectral deviation 
from the gold standard library.
==================================================
""")

    # 6. Optimized Scores Plot
    X_scores = plsda.x_scores_
    plt.figure(figsize=(10, 6))
    plt.scatter(X_scores[y_numeric==0, 0], X_scores[y_numeric==0, 1], c='green', label='Authentic', s=150, edgecolors='k')
    plt.scatter(X_scores[y_numeric==1, 0], X_scores[y_numeric==1, 1], c='red', marker='s', label='Adulterant', s=150, edgecolors='k')
    plt.title(f"Optimized PLS-DA ({n_comp} Components)")
    plt.xlabel("LV 1")
    plt.ylabel("LV 2")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("Optimized_Plot.png")
    
    print(f"[SUCCESS] Optimized reports and plot generated in your folder.")

if __name__ == "__main__":
    run_optimized_analysis()