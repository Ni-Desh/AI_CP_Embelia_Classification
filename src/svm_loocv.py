import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, recall_score, f1_score

def run_loocv_svm():
    # 1. SMART DATA LOADING
    possible_paths = ['Embelia_UV.csv', 'data/Embelia_UV.csv', '../data/Embelia_UV.csv']
    data_file = next((p for p in possible_paths if os.path.exists(p)), None)
    
    if data_file is None:
        print("\n[ERROR] File 'Embelia_UV.csv' not found!")
        return
    
    df = pd.read_csv(data_file)
    X = df.iloc[:, 1:].values
    y_clean = df.iloc[:, 0].str.strip().str.replace(' ', '_').str.lower()
    y_numeric = np.where(y_clean == 'embelia_ribes', 0, 1)

    # 2. LOOCV Setup
    loo = LeaveOneOut()
    y_true = []
    y_pred = []
    confidences = []

    print("\n" + "="*45)
    print(f"     RUNNING SVM LOOCV (6 ITERATIONS)")
    print("="*45)

    # 3. The LOOCV Loop (Resetting the brain every time)
    for train_index, test_index in loo.split(X):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y_numeric[train_index], y_numeric[test_index]

        # Scaling (Reset for every round to avoid data leakage)
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        # Train SVM (Linear Kernel for spectral data)
        # probability=True allows us to get the Match Confidence %
        model = SVC(kernel='linear', probability=True, random_state=42)
        model.fit(X_train_s, y_train)

        # Predict the "Hidden" sample
        pred = model.predict(X_test_s)[0]
        # Probability of the hidden sample being Authentic (Class 0)
        prob = model.predict_proba(X_test_s)[0][0] * 100

        y_true.append(y_test[0])
        y_pred.append(pred)
        confidences.append(prob)

    # 4. Global Performance Metrics
    acc = accuracy_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    
    print(f"Cross-Validated Accuracy : {acc:.4f}")
    print(f"Cross-Validated Recall   : {rec:.4f}")
    print("="*45)

    # 5. Generate Individual SVM Reports
    for i in range(len(df)):
        sample_id = i + 1
        verdict = "PASS" if y_pred[i] == 0 else "FAIL"
        with open(f"SVM_LOOCV_Report_{sample_id}.txt", "w") as f:
            f.write(f"SVM AUTHENTICATION (LOOCV VALIDATED)\n")
            f.write(f"------------------------------------\n")
            f.write(f"Sample ID: UV-SVM-{sample_id}\n")
            f.write(f"Verdict: {verdict}\n")
            f.write(f"Match Confidence: {confidences[i]:.4f}%\n")
            f.write(f"Validated Accuracy: {acc*100}%\n")

    print(f"[SUCCESS] 6 SVM Reports generated. Verify them against PLS-DA.")

if __name__ == "__main__":
    run_loocv_svm()