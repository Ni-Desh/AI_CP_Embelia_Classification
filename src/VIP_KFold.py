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

def run_adaptive_industry_analysis():
    # --- 1. SETTINGS ---
    train_file = 'data/Embelia_UV.csv'
    test_file  = 'data/Embelia_UV.csv' # Change this when you have new samples
    
    if not os.path.exists(train_file):
        print(f"Error: {train_file} not found!")
        return

    # --- 2. TRAIN DATA PREPARATION ---
    df_train = pd.read_csv(train_file)
    y_train = np.where(df_train.iloc[:, 0].str.contains('ribes', case=False), 0, 1)
    
    # Separate Features (Wavelengths)
    X_train_df = df_train.iloc[:, 1:]
    
    # Remove columns with no data change (zero variance)
    variances = X_train_df.var()
    active_wavelength_names = variances[variances > 0].index.tolist()
    X_train_cleaned = X_train_df[active_wavelength_names]
    
    # Fit Scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_cleaned)

    # --- 3. VIP FEATURE SELECTION ---
    min_size = np.min(np.bincount(y_train))
    n_comp = min(2, min_size - 1) if min_size > 1 else 1
    
    selector = PLSRegression(n_components=n_comp).fit(X_train_scaled, y_train)
    vip_scores = calculate_vip(selector)
    
    # Identify Wavelengths with VIP >= 1.0
    important_idx = np.where(vip_scores >= 1.0)[0]
    important_wavelength_names = [active_wavelength_names[i] for i in important_idx]
    
    # Save Important Wavelengths to CSV (As requested)
    pd.DataFrame(important_wavelength_names, columns=["Important_Wavelengths"]).to_csv("Important_Wavlength_KFold.csv", index=False)
    print(f"[SUCCESS] {len(important_wavelength_names)} wavelengths saved to 'Important_Wavlength_KFold.csv'")

    # --- 4. INTERNAL K-FOLD VALIDATION ---
    K_value = min(5, min_size)
    if min_size < 2:
        print("Data too small for K-Fold. Skipping validation.")
    else:
        print(f"\n[SYSTEM] Running {K_value}-Fold Internal Validation...")
        skf = StratifiedKFold(n_splits=K_value, shuffle=True, random_state=42)
        X_refined = X_train_scaled[:, important_idx]
        
        fold_acc = []
        for train_idx, val_idx in skf.split(X_refined, y_train):
            pls = PLSRegression(n_components=n_comp).fit(X_refined[train_idx], y_train[train_idx])
            preds = [1 if p > 0.5 else 0 for p in pls.predict(X_refined[val_idx]).flatten()]
            fold_acc.append(accuracy_score(y_train[val_idx], preds))
        
        print(f"Average Internal Accuracy: {np.mean(fold_acc)*100:.2f}%")

    # --- 5. EXTERNAL TESTING (With Robust Feature Alignment) ---
    if os.path.exists(test_file):
        print(f"\n{'='*120}")
        print(f" EXTERNAL TEST REPORT: {test_file}")
        print(f"{'Sample':<8} | {'Original Label':<30} | {'PLS Match %':<15} | {'SVM':<8} | {'CONSENSUS'}")
        print("-" * 120)

        df_test = pd.read_csv(test_file)
        
        # CRITICAL FIX: Explicitly select ONLY the wavelengths we trained on
        # This prevents the "800 vs 799" feature error
        try:
            X_test_cleaned = df_test[active_wavelength_names]
        except KeyError as e:
            print(f"Error: Test file is missing required wavelength columns: {e}")
            return

        # Scale and filter using the Training standard
        X_test_scaled = scaler.transform(X_test_cleaned)
        X_test_refined = X_test_scaled[:, important_idx]

        # Final models trained on all training data
        final_pls = PLSRegression(n_components=n_comp).fit(X_train_scaled[:, important_idx], y_train)
        final_svm = SVC(kernel='linear', C=1.0).fit(X_train_scaled[:, important_idx], y_train)

        test_pls_raw = final_pls.predict(X_test_refined).flatten()
        test_svm_preds = final_svm.predict(X_test_refined)

        for i in range(len(df_test)):
            match_score = max(0, min(100, (1 - abs(test_pls_raw[i])) * 100))
            pls_v = "PASS" if test_pls_raw[i] < 0.5 else "FAIL"
            svm_v = "PASS" if test_svm_preds[i] == 0 else "FAIL"
            decision = "PASS (Authentic)" if (pls_v=="PASS" and svm_v=="PASS") else "FAIL (Suspect)"
            
            print(f"Sample {i+1:02d} | {df_test.iloc[i, 0][:30]:<30} | {match_score:6.2f}% ({pls_v}) | {svm_v:<8} | {decision}")
        
        print(f"{'='*120}")
    else:
        print(f"\n[INFO] To test new samples, create a file named '{test_file}'")

if __name__ == "__main__":
    run_adaptive_industry_analysis()