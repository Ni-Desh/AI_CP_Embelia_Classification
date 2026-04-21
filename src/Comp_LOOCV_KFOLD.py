import pandas as pd
import numpy as np
import os
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, LeaveOneOut
from sklearn.metrics import accuracy_score

# ============================================================
# FUNCTION: Calculate VIP (Variable Importance in Projection)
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

def run_industry_analysis():
    # --- 1. CONFIGURATION (Using data/ prefix) ---
    train_path = 'data/Embelia_UV.csv'
    test_path  = 'data/Embelia_UV.csv' # Ensure your test file is in the data folder
    
    if not os.path.exists(train_path):
        print(f"Error: {train_path} not found! Check if 'data' folder exists.")
        return

    # --- 2. LOAD & PRE-PROCESS TRAINING DATA ---
    df_train = pd.read_csv(train_path)
    y_train = np.where(df_train.iloc[:, 0].str.contains('ribes', case=False), 0, 1)
    
    # Store wavelength names for alignment
    all_wavelength_names = df_train.columns[1:]
    X_train_raw = df_train.iloc[:, 1:]

    # Remove zero variance columns
    variances = X_train_raw.var()
    active_cols = variances[variances > 0].index.tolist()
    X_train_cleaned = X_train_raw[active_cols]
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_cleaned)

    # --- 3. VIP FEATURE SELECTION ---
    n_comp = 2 # Best for small datasets
    selector = PLSRegression(n_components=n_comp).fit(X_train_scaled, y_train)
    vip_scores = calculate_vip(selector)
    important_idx = np.where(vip_scores >= 1.0)[0]
    
    # Names of wavelengths to keep
    important_wavelength_names = [active_cols[i] for i in important_idx]
    
    # SAVE REDUCED WAVELENGTHS
    pd.DataFrame(important_wavelength_names, columns=["Important_Wavelengths"]).to_csv("Important_Wavlength_KFold.csv", index=False)
    print(f"[SUCCESS] {len(important_wavelength_names)} VIP markers saved to 'Important_Wavlength_KFold.csv'")

    X_train_final = X_train_scaled[:, important_idx]

    # --- 4. COMPARISON BLOCK: LOOCV vs 3-FOLD ---
    print("\n" + "="*60)
    print("      INTERNAL VALIDATION STABILITY COMPARISON")
    print("="*60)
    
    # LOOCV
    loo = LeaveOneOut()
    loo_preds = []
    for train_idx, val_idx in loo.split(X_train_final):
        m = PLSRegression(n_components=n_comp).fit(X_train_final[train_idx], y_train[train_idx])
        loo_preds.append(1 if m.predict(X_train_final[val_idx])[0] > 0.5 else 0)
    loo_acc = accuracy_score(y_train, loo_preds)

    # 3-Fold
    K = 3
    skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=42)
    kf_accs = []
    for train_idx, val_idx in skf.split(X_train_final, y_train):
        m = PLSRegression(n_components=n_comp).fit(X_train_final[train_idx], y_train[train_idx])
        p = [1 if val > 0.5 else 0 for val in m.predict(X_train_final[val_idx]).flatten()]
        kf_accs.append(accuracy_score(y_train[val_idx], p))
    kf_acc = np.mean(kf_accs)

    print(f"{'Method':<25} | {'Mean Accuracy':<15}")
    print("-" * 60)
    print(f"{'Leave-One-Out (LOOCV)':<25} | {loo_acc*100:6.2f}%")
    print(f"{'3-Fold Validation':<25} | {kf_acc*100:6.2f}%")
    print("=" * 60)

    # --- 5. EXTERNAL TESTING REPORT ---
    if os.path.exists(test_path):
        print(f"\n{'='*120}")
        print(f" INDUSTRY CONSENSUS REPORT (EXTERNAL TEST): {test_path}")
        print(f"{'Sample':<8} | {'Sample Name':<30} | {'PLS Match %':<15} | {'SVM':<8} | {'CONSENSUS DECISION'}")
        print("-" * 120)

        # Final Training on full dataset
        final_pls = PLSRegression(n_components=n_comp).fit(X_train_final, y_train)
        final_svm = SVC(kernel='linear', C=1.0).fit(X_train_final, y_train)

        # Load test file
        df_test = pd.read_csv(test_path)
        
        # Align features: Ensure test data matches training columns
        X_test_aligned = df_test[active_cols]
        X_test_scaled = scaler.transform(X_test_aligned)
        X_test_final = X_test_scaled[:, important_idx]

        # Get Predictions
        pls_scores = final_pls.predict(X_test_final).flatten()
        svm_preds = final_svm.predict(X_test_final)

        for i in range(len(df_test)):
            match_score = max(0, min(100, (1 - abs(pls_scores[i])) * 100))
            pls_label = "PASS" if pls_scores[i] < 0.5 else "FAIL"
            svm_label = "PASS" if svm_preds[i] == 0 else "FAIL"
            
            # Consensus Decision
            if pls_label == "PASS" and svm_label == "PASS":
                decision = "AUTHENTIC"
            elif pls_label == "FAIL" and svm_label == "FAIL":
                decision = "NON-AUTHENTIC"
            else:
                decision = "SUSPECT (QC REJECT)"

            print(f"Sample {i+1:02d} | {df_test.iloc[i, 0][:30]:<30} | {match_score:6.2f}% ({pls_label}) | {svm_label:<8} | {decision}")
        
        print(f"{'='*120}")
    else:
        print(f"\n[INFO] External test file not found at {test_path}. Skipping prediction phase.")

if __name__ == "__main__":
    run_industry_analysis()