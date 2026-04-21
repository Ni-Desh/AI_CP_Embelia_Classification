import pandas as pd
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from scipy.interpolate import interp1d

def predict_external_species(training_csv, test_csv):
    # 1. Load Training Data (The Standard)
    df_train = pd.read_csv(training_csv)
    # Get the wavelength columns (assuming they start from index 1)
    train_wavelengths = np.array([float(c) for c in df_train.columns[1:]])
    X_train = df_train.iloc[:, 1:].values
    y_train = np.where(df_train.iloc[:, 0].str.contains('ribes', case=False), 0, 1)

    # 2. Load the NEW Species Data
    df_new = pd.read_csv(test_csv)
    new_wavelengths = np.array([float(c) for c in df_new.columns[1:]])
    X_new_raw = df_new.iloc[:, 1:].values
    species_name = df_new.iloc[0, 0]

    print(f"\n[INFO] Aligning {species_name} to Training Standard...")

    # 3. ALIGNMENT (Interpolation)
    # This creates a math function to map the new data onto the training wavelengths
    X_new_aligned = []
    for sample in X_new_raw:
        f_interp = interp1d(new_wavelengths, sample, bounds_error=False, fill_value="extrapolate")
        X_new_aligned.append(f_interp(train_wavelengths))
    
    X_new_aligned = np.array(X_new_aligned)

    # 4. Training the "Standard" Model
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new_aligned)

    model = PLSRegression(n_components=5) # Using your optimized 3 LVs
    model.fit(X_train_scaled, y_train)

    # 5. Predict & Generate Match Scores
    preds_raw = model.predict(X_new_scaled).flatten()
    
    print("\n" + "="*50)
    print(f" BLIND TEST RESULTS: {species_name}")
    print("="*50)
    for i, val in enumerate(preds_raw):
        # Calculate Match % (0 = 100% Match, 1 = 0% Match)
        match_pct = max(0, min(100, (1 - abs(val)) * 100))
        verdict = "PASS (Authentic)" if val < 0.1 and match_pct > 80 else "FAIL (NON-AUTHENTIC)"
        print(f"Sample {i+1:02d}: Match Confidence: {match_pct:6.2f}% -> {verdict}")
    print("="*50)

# --- EXECUTION SECTION ---

# 1. Path to your original training data
training_file = 'data/Embelia_UV.csv' 

# 2. Test the first new species (Terminalia)
predict_external_species(training_file, 'data/Terminalia.csv')

# 3. Test the second new species (Rauwolfia)
predict_external_species(training_file, 'data/Rauwolfia_UV.csv')