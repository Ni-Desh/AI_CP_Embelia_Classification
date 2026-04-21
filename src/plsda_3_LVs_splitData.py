import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, recall_score, accuracy_score

# ============================================================
# PLS-DA (3 COMPONENTS) - TRAIN/TEST VALIDATED & CLEANED
# ============================================================

def run_validated_plsda():
    # 1. Data Loading
    possible_paths = ['data/Embelia_UV.csv', '../data/Embelia_UV.csv', 'Embelia_UV.csv']
    data_file = next((p for p in possible_paths if os.path.exists(p)), None)
    
    if data_file is None:
        print("Error: Embelia_UV.csv not found!")
        return
    
    df = pd.read_csv(data_file)
    X = df.iloc[:, 1:].values
    
    # 1.2 DATA CLEANING (Crucial: Fixes the 0% match error)
    # This turns 'Embelia ribes' or 'Embelia_ribes' into 'embelia_ribes'
    y_clean = df.iloc[:, 0].str.strip().str.replace(' ', '_').str.lower()
    y_numeric = np.where(y_clean == 'embelia_ribes', 0, 1)

    # 2. TRAIN-TEST SPLIT (70/30)
    # We use 67% (4 samples) for training and 33% (2 samples) for testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_numeric, test_size=0.33, random_state=42, stratify=y_numeric
    )

    # 3. Scaling (Standardizing)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_all_scaled = scaler.transform(X)

    # 4. PLS-DA Model (3 Latent Variables)
    n_comp = 3
    plsda = PLSRegression(n_components=n_comp)
    plsda.fit(X_train_scaled, y_train)

    # 5. VALIDATION ON TEST DATA
    test_preds_raw = plsda.predict(X_test_scaled).flatten()
    test_preds_binary = (test_preds_raw > 0.5).astype(int)

    acc = accuracy_score(y_test, test_preds_binary)
    rec = recall_score(y_test, test_preds_binary)
    f1 = f1_score(y_test, test_preds_binary)

    print("\n" + "="*45)
    print(f"      PLS-DA VALIDATION ({n_comp} LVs)")
    print("="*45)
    print(f"Test Accuracy : {acc:.4f}")
    print(f"Test Recall   : {rec:.4f} (Adulterant Detection)")
    print(f"Test F1-Score : {f1:.4f}")
    print("="*45)

    # 6. Generate Reports for ALL Samples
    all_preds_raw = plsda.predict(X_all_scaled).flatten()
    all_preds_binary = (all_preds_raw > 0.5).astype(int)

    for i in range(len(df)):
        sample_id = i + 1
        raw_val = all_preds_raw[i]
        
        # Calculate Match % (Closeness to Target 0.0)
        # Using 1 - abs(raw_val) gives the probability of being Authentic
        match_pct = (1 - abs(raw_val)) * 100
        match_pct = max(0, min(100, match_pct)) 
        
        verdict = "PASS" if all_preds_binary[i] == 0 else "FAIL"
        
        with open(f"PLSDA_Validated_Report_{sample_id}.txt", "w") as f:
            f.write(f"""
==================================================
BHIDE FOUNDATION: PLS-DA VALIDATED REPORT
==================================================
Algorithm       : PLS-DA (Partial Least Squares)
Latent Vars     : {n_comp} Components
Validation      : 70/30 Train-Test Split
Sample ID       : BATCH-PLS-VALID-{sample_id}
--------------------------------------------------
VERDICT         : {verdict}
MATCH CONFIDENCE: {match_pct:.4f}%
--------------------------------------------------
VALIDATION METRICS (HELD-OUT DATA):
- Test Accuracy : {acc*100:.1f}%
- Recall        : {rec:.2f}
- F1-Score      : {f1:.2f}

REMARK: This score is calculated using a model 
validated on independent test samples.
==================================================
""")

    # 7. Visualization
    X_scores = plsda.x_scores_
    plt.figure(figsize=(10, 6))
    plt.scatter(X_scores[y_train==0, 0], X_scores[y_train==0, 1], c='green', label='Train: Authentic', s=150, edgecolors='k')
    plt.scatter(X_scores[y_train==1, 0], X_scores[y_train==1, 1], c='red', marker='s', label='Train: Adulterant', s=150, edgecolors='k')
    
    # Project test samples into the same space
    X_test_scores = plsda.transform(X_test_scaled)
    plt.scatter(X_test_scores[:, 0], X_test_scores[:, 1], c='blue', marker='X', s=200, label='Test Samples (Unseen)')

    plt.title(f"Validated PLS-DA: {n_comp} Latent Variables")
    plt.xlabel("LV 1 (Chemical Variance)")
    plt.ylabel("LV 2 (Species Separation)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("PLSDA_Validation_Plot.png")
    
    print(f"[SUCCESS] PLS-DA reports generated. Check your folder.")

if __name__ == "__main__":
    run_validated_plsda()