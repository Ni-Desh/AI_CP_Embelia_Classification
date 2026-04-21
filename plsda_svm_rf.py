import pandas as pd
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from scipy.interpolate import interp1d

def perform_industry_analysis(training_csv, test_csv):
    """
    Range-Adaptive Consensus Model
    Synchronizes training and test ranges, then applies Triple-Check validation.
    """
    
    # 1. LOAD DATA
    df_train = pd.read_csv(training_csv)
    df_test = pd.read_csv(test_csv)
    
    # Raw training data
    full_train_wvl = np.array([float(c) for c in df_train.columns[1:]])
    full_X_train = df_train.iloc[:, 1:].values
    y_train = np.where(df_train.iloc[:, 0].str.contains('ribes', case=False), 0, 1)
    
    # Test data extraction
    test_wvl = np.array([float(c) for c in df_test.columns[1:]])
    X_test_raw = df_test.iloc[:, 1:].values
    species_name = df_test.iloc[0, 0]

    # --- NEW: RANGE SYNCHRONIZATION LAYER ---
    print(f"\n[STEP 1] Synchronizing Spectral Ranges...")
    common_min = max(min(full_train_wvl), min(test_wvl))
    common_max = min(max(full_train_wvl), max(test_wvl))
    
    # Filter training data to only the shared range
    mask = (full_train_wvl >= common_min) & (full_train_wvl <= common_max)
    train_wvl = full_train_wvl[mask]
    X_train = full_X_train[:, mask]
    
    print(f"-> Shared Range identified: {common_min}nm to {common_max}nm")
    print(f"-> Features adjusted from {len(full_train_wvl)} to {len(train_wvl)} columns.")

    # Check for resolution (Gap check)
    avg_gap = np.mean(np.diff(test_wvl))
    if avg_gap > 5.0:
        print(f"REJECTED: Spectral resolution too low ({avg_gap:.2f}nm).")
        return

    # 2. ALIGNMENT (Cubic Spline)
    # Align test data to the synchronized training wavelengths
    X_test_aligned = []
    for row in X_test_raw:
        f = interp1d(test_wvl, row, kind='cubic', bounds_error=False, fill_value="extrapolate")
        X_test_aligned.append(f(train_wvl))
    X_test_aligned = np.array(X_test_aligned)

    # 3. SCALING
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test_aligned)

    # 4. PART 1: VALIDATION (LOOCV on Synchronized Data)
    print(f"[STEP 2] Running Internal Validation (LOOCV) on shared range...")
    loo = LeaveOneOut()
    
    # PLS-DA Accuracy (Fixed logic)
    pls_cv = PLSRegression(n_components=3)
    pls_preds_cv = cross_val_predict(pls_cv, X_train_scaled, y_train, cv=loo).flatten()
    pls_acc = np.mean((pls_preds_cv >= 0.5).astype(int) == y_train) * 100
    
    # SVM Accuracy
    svm_cv = SVC(kernel='rbf')
    svm_acc = np.mean(cross_val_predict(svm_cv, X_train_scaled, y_train, cv=loo) == y_train) * 100

    # Random Forest Accuracy
    rf_cv = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_acc = np.mean(cross_val_predict(rf_cv, X_train_scaled, y_train, cv=loo) == y_train) * 100

    print(f"\n--- INTERNAL MODEL VALIDATION ({common_min}-{common_max} nm) ---")
    print(f"PLS-DA Accuracy: {pls_acc:.2f}% | SVM Accuracy: {svm_acc:.2f}% | RF Accuracy: {rf_acc:.2f}%")
    print("-" * 110)

    # 5. PART 2: THE TRIPLE-CHECK BLIND TEST
    final_pls = PLSRegression(n_components=3).fit(X_train_scaled, y_train)
    final_svm = SVC(kernel='rbf').fit(X_train_scaled, y_train)
    final_rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train_scaled, y_train)

    pls_raw = final_pls.predict(X_test_scaled).flatten()
    svm_preds = final_svm.predict(X_test_scaled)
    rf_preds = final_rf.predict(X_test_scaled)

    print(f"\n{'='*110}")
    print(f" INDUSTRY CONSENSUS REPORT: {species_name}")
    print(f"{'Sample':<10} | {'PLS-DA (Score/Verdict)':<25} | {'SVM':<10} | {'RF':<10} | {'CONSENSUS DECISION'}")
    print("-" * 110)

    for i in range(len(X_test_raw)):
        match_score = max(0, min(100, (1 - abs(pls_raw[i])) * 100))
        
        pls_pass = pls_raw[i] < 0.25 and match_score > 90.0
        svm_pass = svm_preds[i] == 0
        rf_pass = rf_preds[i] == 0
        
        # Strict Industry Consensus Logic
        if pls_pass and svm_pass and rf_pass:
            decision = "PASS (Authentic)"
        elif not pls_pass and not svm_pass and not rf_pass:
            decision = "FAIL (Confirmed Adulterant)"
        else:
            decision = "SUSPECT (QC REJECT - Disagreement)"

        pls_status = "PASS" if pls_pass else "FAIL"
        pls_display = f"{match_score:6.2f}% ({pls_status})"

        print(f"Sample {i+1:02d} | {pls_display:<25} | "
              f"{'PASS' if svm_pass else 'FAIL':<10} | "
              f"{'PASS' if rf_pass else 'FAIL':<10} | {decision}")

    print(f"{'='*110}\n")

# --- EXECUTION ---
perform_industry_analysis('data/Embelia_UV.csv', 'data/Terminalia.csv')