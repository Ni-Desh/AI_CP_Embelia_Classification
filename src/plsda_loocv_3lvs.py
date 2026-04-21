import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score, f1_score, precision_score
from sklearn.model_selection import LeaveOneOut

def run_loocv_plsda():
    # 1. SMART DATA LOADING
    # This looks in the current folder OR the 'data' subfolder
    possible_paths = ['Embelia_UV.csv', 'data/Embelia_UV.csv', '../data/Embelia_UV.csv']
    data_file = next((p for p in possible_paths if os.path.exists(p)), None)
    
    if data_file is None:
        print("\n[ERROR] File 'Embelia_UV.csv' not found!")
        print("Please ensure your CSV is in the 'data' folder.")
        return
    
    df = pd.read_csv(data_file)
    X = df.iloc[:, 1:].values
    y_clean = df.iloc[:, 0].str.strip().str.replace(' ', '_').str.lower()
    y_numeric = np.where(y_clean == 'embelia_ribes', 0, 1)

    # 2. LOOCV Setup
    loo = LeaveOneOut()
    n_comp = 3
    y_true = []
    y_pred = []
    match_scores = []

    print("\n" + "="*45)
    print(f"   RUNNING PLS-DA LOOCV (6 ITERATIONS)")
    print("="*45)

    # 3. The LOOCV Loop
    # Hides 1 sample, trains on 5, predicts the 1 hidden sample
    for train_index, test_index in loo.split(X):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y_numeric[train_index], y_numeric[test_index]

        # Scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train PLS-DA
        plsda = PLSRegression(n_components=n_comp)
        plsda.fit(X_train_scaled, y_train)

        # Predict the "Hidden" sample
        raw_pred = plsda.predict(X_test_scaled).flatten()[0]
        binary_pred = 1 if raw_pred > 0.5 else 0
        
        y_true.append(y_test[0])
        y_pred.append(binary_pred)
        
        # Calculate Match % (Distance from the target 0.0)
        score = (1 - abs(raw_pred)) * 100
        match_scores.append(max(0, min(100, score)))

    # 4. Final Performance Metrics
    acc = accuracy_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print(f"Cross-Validated Accuracy : {acc:.4f}")
    print(f"Cross-Validated Recall   : {rec:.4f}")
    print(f"Cross-Validated F1-Score : {f1:.4f}")
    print("="*45)

    # 5. Generate Reports
    for i in range(len(df)):
        sample_id = i + 1
        verdict = "PASS" if y_pred[i] == 0 else "FAIL"
        with open(f"PLSDA_LOOCV_Report_{sample_id}.txt", "w") as f:
            f.write(f"SAMPLE {sample_id} AUTHENTICATION (LOOCV)\n")
            f.write(f"Verdict: {verdict}\n")
            f.write(f"Match Confidence: {match_scores[i]:.4f}%\n")
            f.write(f"Validation Mode: Leave-One-Out Cross-Validation\n")

    # 6. Final Plot
    scaler_final = StandardScaler()
    X_scaled_all = scaler_final.fit_transform(X)
    pls_final = PLSRegression(n_components=n_comp)
    pls_final.fit(X_scaled_all, y_numeric)
    X_scores = pls_final.x_scores_

    plt.figure(figsize=(10, 6))
    plt.scatter(X_scores[y_numeric==0, 0], X_scores[y_numeric==0, 1], c='green', label='Authentic', s=150, edgecolors='k')
    plt.scatter(X_scores[y_numeric==1, 0], X_scores[y_numeric==1, 1], c='red', marker='s', label='Adulterant', s=150, edgecolors='k')
    plt.title("PLS-DA LOOCV: High-Confidence Authentication Map")
    plt.xlabel("Latent Variable 1")
    plt.ylabel("Latent Variable 2")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("PLSDA_LOOCV_Plot.png")
    
    print(f"\n[SUCCESS] 6 Reports and Plot generated in your main folder.")

if __name__ == "__main__":
    run_loocv_plsda()