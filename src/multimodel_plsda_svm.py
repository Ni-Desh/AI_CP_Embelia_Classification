import pandas as pd
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from scipy.interpolate import interp1d

def perform_industry_analysis(training_csv, test_csv):
    """
    Consensus Model for Botanical Authentication
    Algorithms: PLS-DA (3 LVs) & SVM (RBF)
    Validation: LOOCV (Leave-One-Out Cross-Validation)
    """
    
    # 1. LOAD DATA
    df_train = pd.read_csv(training_csv)
    df_test = pd.read_csv(test_csv)
    
    # Extract Wavelengths and Features
    train_wvl = np.array([float(c) for c in df_train.columns[1:]])
    test_wvl = np.array([float(c) for c in df_test.columns[1:]])
    
    X_train = df_train.iloc[:, 1:].values
    # Target: 0 = Authentic (Embelia), 1 = Others/Adulterants
    y_train = np.where(df_train.iloc[:, 0].str.contains('ribes', case=False), 0, 1)
    
    X_test_raw = df_test.iloc[:, 1:].values
    species_name = df_test.iloc[0, 0]

    # 2. ALIGNMENT (Cubic Interpolation for better peak preservation)
    X_test_aligned = []
    for row in X_test_raw:
        # Changed to 'cubic' for industrial accuracy
        f = interp1d(test_wvl, row, kind='cubic', bounds_error=False, fill_value="extrapolate")
        X_test_aligned.append(f(train_wvl))
    X_test_aligned = np.array(X_test_aligned)

    # 3. SCALING
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test_aligned)

    # 4. PART 1: VALIDATION (LOOCV)
    loo = LeaveOneOut()
    
    # --- FIX: PLS-DA Accuracy Calculation ---
    pls_cv = PLSRegression(n_components=3)
    pls_preds_cv = cross_val_predict(pls_cv, X_train_scaled, y_train, cv=loo).flatten()
    
    # Logic: If prediction >= 0.5, it's an Adulterant (1). If < 0.5, it's Authentic (0).
    # This matches y_train correctly so accuracy will show 100% if the model is correct.
    pls_acc = np.mean((pls_preds_cv >= 0.5).astype(int) == y_train) * 100
    
    # SVM Accuracy
    svm_cv = SVC(kernel='rbf')
    svm_preds_cv = cross_val_predict(svm_cv, X_train_scaled, y_train, cv=loo)
    svm_acc = np.mean(svm_preds_cv == y_train) * 100

    print(f"\n--- INTERNAL MODEL VALIDATION (LOOCV) ---")
    print(f"PLS-DA (3 LVs) Accuracy: {pls_acc:.2f}%")
    print(f"SVM (RBF Kernel) Accuracy: {svm_acc:.2f}%")
    print("-" * 60)

    # 5. PART 2: THE BLIND TEST (Consensus Logic)
    final_pls = PLSRegression(n_components=3).fit(X_train_scaled, y_train)
    final_svm = SVC(kernel='rbf').fit(X_train_scaled, y_train)

    pls_raw = final_pls.predict(X_test_scaled).flatten()
    svm_preds = final_svm.predict(X_test_scaled)

    print(f"\n{'='*110}")
    print(f" INDUSTRY CONSENSUS REPORT: {species_name}")
    # Header updated to show Score and Verdict for PLS-DA
    print(f"{'Sample':<10} | {'PLS-DA (Score / Verdict)':<28} | {'SVM Verdict':<15} | {'CONSENSUS DECISION'}")
    print("-" * 110)

    for i in range(len(X_test_raw)):
        # Match Score Logic
        match_score = max(0, min(100, (1 - abs(pls_raw[i])) * 100))
        
        # Binary Verdicts
        pls_pass = pls_raw[i] < 0.25 and match_score > 90.0 
        svm_pass = svm_preds[i] == 0 
        
        # Determine PLS text display
        pls_label = "PASS" if pls_pass else "FAIL"
        pls_col_display = f"{match_score:6.2f}% ({pls_label})"
        
        # INDUSTRY DECISION MATRIX
        if pls_pass and svm_pass:
            decision = "PASS (Authentic)"
        elif not pls_pass and not svm_pass:
            decision = "FAIL (Non-Authentic)"
        else:
            decision = "SUSPECT (QC REJECT - Disagreement)"

        print(f"Sample {i+1:02d} | {pls_col_display:<28} | {'PASS' if svm_pass else 'FAIL':<15} | {decision}")

    print(f"{'='*110}\n")

# --- EXECUTION ---
perform_industry_analysis('data/Embelia_UV.csv', 'data/Embelia_UV.csv')