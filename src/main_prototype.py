import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from datetime import datetime

# ============================================================
# BHIDE FOUNDATION - INTELLIGENT AUTHENTICATION SYSTEM
# ============================================================

def run_intelligent_analysis():
    # 1. Load the Reference Library (The Excel sheet)
    data_file = 'data/Embelia_UV.xlsx'
    if not os.path.exists(data_file):
        data_file = 'data/Embelia_UV.csv'

    df = pd.read_excel(data_file) if data_file.endswith('.xlsx') else pd.read_csv(data_file)
    
    # 2. Extract UV Data (The Chemical Fingerprint)
    X = df.iloc[:, 1:].values  # All the wavelength numbers
    y = df.iloc[:, 0].values   # The labels
    
    # 3. PCA Engine: Transform numbers into Coordinates
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    # 4. Define the "Gold Standard" Center
    # We take the average coordinates of the known 'Embelia ribes' (first 3 rows)
    authentic_coords = X_pca[0:3]
    gold_standard_center = np.mean(authentic_coords, axis=0)
    
    # Industry Threshold: How far can a sample be before it's "Fake"?
    # (Mathematically determined by the variance of the authentic group)++
    threshold = np.max(np.linalg.norm(authentic_coords - gold_standard_center, axis=1)) * 1.5
#variance/spread, straigh line distance 
    print(f"\n[SYSTEM] Analyzing {len(df)} samples...")

    # 5. TEST EVERY RECORD (Including any new rows you added)
    for i in range(len(df)):
        sample_id = i + 1
        current_coords = X_pca[i]
        
        # CALCULATE THE DISTANCE (The true UV Comparison)
        # This is the "Euclidean Distance" between the sample and the Gold Standard
        distance = np.linalg.norm(current_coords - gold_standard_center)
        
        # VERDICT LOGIC (Requirement 5.1)
        if distance <= threshold:
            verdict = "PASS"
            classification = "AUTHENTIC VIDANGA"
            remark = f"Match found. Distance: {distance:.2f} (Within limit of {threshold:.2f})"
        else:
            verdict = "FAIL"
            classification = "ADULTERATED / UNKNOWN"
            remark = f"Anomaly detected! Distance: {distance:.2f} (Exceeds limit of {threshold:.2f})"

        # 6. GENERATE THE REPORT (Requirement 5.3)
        report_filename = f"Final_Report_Sample_{sample_id}.txt"
        with open(report_filename, "w") as f:
            f.write(f"""
==================================================
BHIDE FOUNDATION: BOTANICAL AUTHENTICATION REPORT
==================================================
Sample ID      : BATCH-2026-00{sample_id}
Status         : {verdict}
Classification : {classification}

TECHNICAL ANALYSIS:
- Reference Species : Embelia ribes (Vidanga)
- Tested Species    : {y[i]}
- Spectral Distance : {distance:.4f}
- Quality Limit     : {threshold:.4f}

REMARK: {remark}
==================================================
""")

        # 7. VISUAL PROOF (The PCA Map)
        plt.figure(figsize=(8, 5))
        # Plot all points
        plt.scatter(X_pca[:, 0], X_pca[:, 1], c='lightgray', label='Database')
        # Highlight Authentic Group
        plt.scatter(X_pca[0:3, 0], X_pca[0:3, 1], edgecolors='green', facecolors='none', s=200, label='Gold Standard Zone')
        # Highlight the current sample
        color = 'blue' if verdict == "PASS" else 'red'
        plt.scatter(current_coords[0], current_coords[1], color=color, marker='X', s=150, label='Tested Sample')
        
        plt.title(f"PCA Analysis: Sample {sample_id} ({verdict})")
        plt.legend()
        plt.savefig(f"Final_Map_Sample_{sample_id}.png")
        plt.close()

    print(f"[SUCCESS] All {len(df)} reports generated in the current directory.")

if __name__ == "__main__":
    run_intelligent_analysis()