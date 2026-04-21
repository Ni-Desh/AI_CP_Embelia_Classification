import pandas as pd
import numpy as np
import os
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier

# 1. Load Data with safety check
file_path = 'data/Embelia_UV.xlsx' 

if not os.path.exists(file_path):
    print(f"Error: File not found at {file_path}. Check your 'data' folder.")
else:
    # Use read_excel for .xlsx files
    df = pd.read_excel(file_path)

    # 2. X and y selection
    # Assuming Column 0 is Species Name and Columns 1 onwards are Wavelengths
    X = df.iloc[:, 1:].values 
    y = df.iloc[:, 0].values

    # 3. Preprocessing: Scaling is mandatory for Spectral data
    # This centers the absorbance values so the AI focuses on the 'peaks'
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 4. Define Models
    loo = LeaveOneOut()
    models = {
        "SVM (Linear)": SVC(kernel='linear', probability=True),
        "LDA": LinearDiscriminantAnalysis(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    print(f"--- Botanical Authentication Report (N={len(y)}) ---")
    print("Method: Leave-One-Out Cross-Validation (LOOCV)\n")

    results = {}
    for name, model in models.items():
        scores = cross_val_score(model, X_scaled, y, cv=loo)
        accuracy = scores.mean() * 100
        results[name] = accuracy
        print(f"{name}: {accuracy:.2f}% Accuracy")

    # 5. Final Recommendation Logic
    print("\n--- Industry Recommendation ---")
    if results["SVM (Linear)"] == 100.0 and results["LDA"] == 100.0:
        print("Selection: SVM (Support Vector Machine)")
        print("Reason: SVM is more robust for high-dimensional UV-Vis spectra with small sample sizes.")
    elif results["LDA"] > results["SVM (Linear)"]:
        print("Selection: LDA")
        print("Reason: LDA provided better group separation for this specific extract batch.")
    else:
        print("Selection: SVM")