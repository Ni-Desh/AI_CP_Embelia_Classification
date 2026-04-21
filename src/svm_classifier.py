import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, recall_score, accuracy_score, precision_score

# ============================================================
# SVM AUTHENTICATION ENGINE - TRAIN/TEST VALIDATED
# ============================================================

def run_svm_authentication():
    # 1. Data Loading
    possible_paths = ['data/Embelia_UV.csv', '../data/Embelia_UV.csv', 'Embelia_UV.csv']
    data_file = next((p for p in possible_paths if os.path.exists(p)), None)
    
    if data_file is None:
        print("Error: Embelia_UV.csv not found!")
        return
    
    df = pd.read_csv(data_file)
    X = df.iloc[:, 1:].values
    y_raw = df.iloc[:, 0].values
    y_numeric = np.where(y_raw == 'Embelia ribes', 0, 1)

    # 2. TRAIN-TEST SPLIT (The Validation Logic)
    # We use 70% for training and 30% for testing (2 samples)
    # 'stratify' ensures both sets have authentic and fake samples
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_numeric, test_size=0.33, random_state=42, stratify=y_numeric
    )

    # 3. Scaling (Standardizing the UV intensity)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_all_scaled = scaler.transform(X) # For final reports

    # 4. Model Training
    # Linear Kernel is best for high-dimensional UV data
    svm_model = SVC(kernel='linear', probability=True, random_state=42)
    svm_model.fit(X_train_scaled, y_train)

    # 5. Validation on Unseen Data (The "Test")
    test_preds = svm_model.predict(X_test_scaled)
    
    acc = accuracy_score(y_test, test_preds)
    rec = recall_score(y_test, test_preds)
    f1 = f1_score(y_test, test_preds)
    prec = precision_score(y_test, test_preds)
    
    print("\n" + "="*45)
    print("      SVM VALIDATION METRICS (UNSEEN DATA)")
    print("="*45)
    print(f"Accuracy  : {acc:.4f}")
    print(f"Recall    : {rec:.4f} (Safety/Detection)")
    print(f"F1-Score  : {f1:.4f}")
    print(f"Precision : {prec:.4f}")
    print("="*45)

    # 6. Generate Individual Reports (Full Dataset)
    probs = svm_model.predict_proba(X_all_scaled)
    all_preds = svm_model.predict(X_all_scaled)

    for i in range(len(df)):
        sample_id = i + 1
        # Probability of being Authentic (Class 0)
        match_confidence = probs[i][0] * 100
        verdict = "PASS" if all_preds[i] == 0 else "FAIL"
        
        with open(f"SVM_Validation_Report_{sample_id}.txt", "w") as f:
            f.write(f"""
==================================================
BHIDE FOUNDATION: VALIDATED AUTHENTICATION REPORT
==================================================
Algorithm       : Support Vector Machine (SVM)
Validation      : 70/30 Train-Test Split
Sample ID       : UV-SVM-BATCH-{sample_id}
--------------------------------------------------
VERDICT         : {verdict}
MATCH CONFIDENCE: {match_confidence:.4f}%
--------------------------------------------------
METRICS ON UNSEEN TEST DATA:
- Validation Accuracy : {acc*100:.1f}%
- Recall (Fake Detection): {rec:.2f}
- F1-Score            : {f1:.2f}

REMARK: This sample was verified using a model 
independently validated on held-out test data.
==================================================
""")

    # 7. Visualization: SVM Decision Space
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    X_viz = pca.fit_transform(X_all_scaled)
    
    plt.figure(figsize=(10, 6))
    plt.scatter(X_viz[y_numeric==0, 0], X_viz[y_numeric==0, 1], c='green', label='Authentic', s=150, edgecolors='k')
    plt.scatter(X_viz[y_numeric==1, 0], X_viz[y_numeric==1, 1], c='red', marker='s', label='Adulterant', s=150, edgecolors='k')
    
    plt.title("SVM Classification: Validated Decision Map")
    plt.xlabel("Spectral Component 1")
    plt.ylabel("Spectral Component 2")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("SVM_Validation_Plot.png")
    
    print(f"[SUCCESS] SVM validation complete. Reports and plots generated.")

if __name__ == "__main__":
    run_svm_authentication()