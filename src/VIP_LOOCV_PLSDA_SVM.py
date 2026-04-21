import pandas as pd
import numpy as np
import os
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score

# ============================================================
# VIP CALCULATION FUNCTION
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

def run_industry_model():
    # --- 1. CONFIGURATION ---
    train_file = 'data/Embelia_UV.csv'
    test_file  = 'data/Embelia_UV.csv' # External unknown file
    
    if not os.path.exists(train_file):
        print(f"Error: {train_file} not found!")
        return

    # --- 2. DATA PREPARATION ---
    df_train = pd.read_csv(train_file)
    X_train_raw = df_train.iloc[:, 1:].values
    y_train = np.where(df_train.iloc[:, 0].str.contains('ribes', case=False), 0, 1)
    wavelength_names = df_train.columns[1:]

    # Clean variances
    variances = np.var(X_train_raw, axis=0)
    valid_cols = variances > 0
    X_train_cleaned = X_train_raw[:, valid_cols]
    active_wavelengths = wavelength_names[valid_cols]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_cleaned)

    # --- 3. VIP FEATURE SELECTION ---
    # Using 2 LVs for initial selection to avoid overfitting on 6 samples
    selector = PLSRegression(n_components=3).fit(X_train_scaled, y_train)
    vip_scores = calculate_vip(selector)
    important_idx = np.where(vip_scores >= 1.0)[0]
    X_train_final = X_train_scaled[:, important_idx]
    final_wavelength_names = active_wavelengths[important_idx]

    # Save the list for reference
    pd.DataFrame(final_wavelength_names, columns=["Important_Wavelengths"]).to_csv("Important_Wavelengths_LOOCV.csv", index=False)

    # --- 4. INTERNAL LOOCV (PROVING THE MODEL WORKS) ---
    loo = LeaveOneOut()
    loo_preds = []
    
    # We use 2 LVs here because with only 6 samples, 3 LVs might cause a math error in LOOCV
    # (One fold would only have 5 samples to train on)
    n_lvs = 2 

    for train_idx, val_idx in loo.split(X_train_final):
        pls_loo = PLSRegression(n_components=n_lvs).fit(X_train_final[train_idx], y_train[train_idx])
        pred = 1 if pls_loo.predict(X_train_final[val_idx])[0] > 0.5 else 0
        loo_preds.append(pred)

    internal_acc = accuracy_score(y_train, loo_preds)
    print(f"Model trained. Internal LOOCV Accuracy: {internal_acc*100:.2f}%")

    # --- 5. EXTERNAL TESTING ---
    if os.path.exists(test_file):
        print(f"\n{'='*115}")
        print(f" EXTERNAL TEST REPORT: {test_file}")
        print(f"{'Sample':<8} | {'Sample Name':<30} | {'PLS Match %':<15} | {'SVM':<10} | {'FINAL DECISION'}")
        print("-" * 115)

        # Train Final models on all 6 samples
        pls_final = PLSRegression(n_components=n_lvs).fit(X_train_final, y_train)
        svm_final = SVC(kernel='linear', C=1.0).fit(X_train_final, y_train)

        df_test = pd.read_csv(test_file)
        # Force alignment of columns
        X_test_scaled = scaler.transform(df_test[active_wavelengths].values)
        X_test_final = X_test_scaled[:, important_idx]

        pls_res = pls_final.predict(X_test_final).flatten()
        svm_res = svm_final.predict(X_test_final)

        for i in range(len(df_test)):
            score = max(0, min(100, (1 - abs(pls_res[i])) * 100))
            pls_v = "PASS" if pls_res[i] < 0.5 else "FAIL"
            svm_v = "PASS" if svm_res[i] == 0 else "FAIL"
            
            decision = "AUTHENTIC" if (pls_v == "PASS" and svm_v == "PASS") else \
                       "NON-AUTHENTIC" if (pls_v == "FAIL" and svm_v == "FAIL") else "SUSPECT"

            print(f"Sample {i+1:02d} | {df_test.iloc[i, 0][:30]:<30} | {score:6.2f}% ({pls_v}) | {svm_v:<10} | {decision}")
        print(f"{'='*115}")

if __name__ == "__main__":
    run_industry_model()