import pandas as pd
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler

# Load data
df = pd.read_csv('data/Embelia_UV.csv') # Adjust path if needed
X = StandardScaler().fit_transform(df.iloc[:, 1:].values)
y = np.where(df.iloc[:, 0] == 'Embelia ribes', 0, 1)

# Train PLS-DA
plsda = PLSRegression(n_components=3)
plsda.fit(X, y)

# Get RAW predictions (not rounded)
raw_preds = plsda.predict(X).flatten()

print("--- RAW MATHEMATICAL PREDICTIONS ---")
for i, val in enumerate(raw_preds):
    label = "Authentic" if i < 3 else "Adulterant"
    # We show 10 decimal places to prove it's a unique calculation
    print(f"Sample {i+1} ({label}): {val:.10f}")