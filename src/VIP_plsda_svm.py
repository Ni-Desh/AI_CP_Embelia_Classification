import pandas as pd
import numpy as np
import os
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# ============================================================
# VIP CALCULATION FUNCTION (Fixed)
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

def run_external_testing():
    # --- 1. CONFIGURATION ---
    train_file = 'data/Embelia_UV.csv'
    test_file  = 'data/Rauwolfia_UV.csv'  # <--- CHANGE THIS FILENAME FOR TESTING
    
    if not os.path.exists(train_file):
        print(f"Error: Training file {train_file} not found!")
        return

    # --- 2. TRAINING PHASE (Learning from Embelia) ---
    df_train = pd.read_csv(train_file)
    X_train_raw = df_train.iloc[:, 1:].values
    y_train = np.where(df_train.iloc[:, 0].str.contains('ribes', case=False), 0, 1)
    wavelength_names = df_train.columns[1:]

    # Clean & Scale based on Training Data
    variances = np.var(X_train_raw, axis=0)
    valid_cols = variances > 0
    X_train_cleaned = X_train_raw[:, valid_cols]
    active_wavelengths = wavelength_names[valid_cols]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_cleaned)

    # Feature Selection (VIP)
    selector = PLSRegression(n_components=3).fit(X_train_scaled, y_train)
    vip_scores = calculate_vip(selector)
    important_idx = np.where(vip_scores >= 1.0)[0]
    
    # Final Training Set (Reduced)
    X_train_final = X_train_scaled[:, important_idx]
    final_wavelength_names = active_wavelengths[important_idx]

    # Train Final Models
    pls_final = PLSRegression(n_components=3).fit(X_train_final, y_train)
    svm_final = SVC(kernel='linear', C=1.0, probability=True).fit(X_train_final, y_train)

    print(f"Model Trained on {train_file} using {len(final_wavelength_names)} wavelengths.")

    # --- 3. TESTING PHASE (Predicting New File) ---
    if not os.path.exists(test_file):
        print(f"\n[WAITING] Test file '{test_file}' not found. Please provide it to see predictions.")
        return

    print(f"Predicting samples from: {test_file}...")
    df_test = pd.read_csv(test_file)
    
    # 1. Match columns (ensure test file has the same wavelengths as training)
    try:
        X_test_raw = df_test[final_wavelength_names].values
    except KeyError:
        print("Error: The test file is missing some required wavelength columns!")
        return

    # 2. Apply the SAME scaling used in training
    X_test_scaled = scaler.transform(df_test[active_wavelengths].values) # Scale all active
    X_test_final = X_test_scaled[:, important_idx] # Keep only VIP ones

    # 3. Get Predictions
    pls_results = pls_final.predict(X_test_final).flatten()
    svm_results = svm_final.predict(X_test_final)

    # --- 4. REPORT GENERATION ---
    print(f"\n{'='*110}")
    print(f" EXTERNAL TEST REPORT: {test_file}")
    print(f"{'Sample':<8} | {'Original Label':<25} | {'PLS Score':<12} | {'SVM':<10} | {'FINAL DECISION'}")
    print("-" * 110)

    for i in range(len(df_test)):
        sample_name = df_test.iloc[i, 0]
        score = max(0, min(100, (1 - abs(pls_results[i])) * 100))
        
        pls_verdict = "PASS" if pls_results[i] < 0.5 else "FAIL"
        svm_verdict = "PASS" if svm_results[i] == 0 else "FAIL"
        
        if pls_verdict == "PASS" and svm_verdict == "PASS":
            decision = "AUTHENTIC"
        elif pls_verdict == "FAIL" and svm_verdict == "FAIL":
            decision = "NON-AUTHENTIC"
        else:
            decision = "SUSPECT / MIXED"

        print(f"Sample {i+1:02d} | {sample_name:<25} | {score:6.2f}% ({pls_verdict}) | {svm_verdict:<10} | {decision}")

    print(f"{'='*110}")

if __name__ == "__main__":
    run_external_testing()