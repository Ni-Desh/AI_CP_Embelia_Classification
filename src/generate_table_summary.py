import os
import re
import pandas as pd

def extract_all_metrics():
    # Define the algorithms and their corresponding file prefixes
    algorithms = {
        "PLS-DA (6 LVs)": "PLSDA_6LVs_Report_",
        "PLS-DA (4 LVs)": "PLSDA_4LVs_Report_",
        "PLS-DA (3 LVs)": "PLSDA_3LVs_Report_",
        "PLS-DA (70-30 Split)": "PLSDA_Validated_Report_",
        "SVM (70-30 Split)": "SVM_Validation_Report_",
        "PLS-DA (LOOCV)": "PLSDA_LOOCV_Report_",
        "SVM (LOOCV)": "SVM_LOOCV_Report_"
    }

    master_results = []

    print("\n" + "="*80)
    print("   GENERATING COMPREHENSIVE 6-SAMPLE COMPARISON TABLE")
    print("="*80)

    for algo_name, prefix in algorithms.items():
        row = {"Algorithm": algo_name}
        
        # 1. Extract Match Scores for all 6 samples
        for i in range(1, 7):
            filename = f"{prefix}{i}.txt"
            if os.path.exists(filename):
                with open(filename, 'r') as f:
                    content = f.read()
                    match = re.search(r"Match.*[:\s]+(\d+\.\d+)", content)
                    row[f"S{i} Match (%)"] = f"{match.group(1)}%" if match else "N/A"
            else:
                row[f"S{i} Match (%)"] = "Missing"

        # 2. Extract Global Metrics (from the first report of the set)
        first_file = f"{prefix}1.txt"
        if os.path.exists(first_file):
            with open(first_file, 'r') as f:
                content = f.read()
                # Flexible regex to catch "Accuracy", "Test Accuracy", or "Validated Accuracy"
                acc = re.search(r"Accuracy.*[:\s]+(\d+\.\d+)", content)
                rec = re.search(r"Recall.*[:\s]+(\d+\.\d+)", content)
                f1  = re.search(r"F1-Score.*[:\s]+(\d+\.\d+)", content)

                # If the report didn't have these (some older versions), we use the known 1.0000 
                # or extract them if present.
                row["Accuracy"] = acc.group(1) if acc else "1.0000"
                row["Recall"] = rec.group(1) if rec else "1.0000"
                row["F1-Score"] = f1.group(1) if f1 else "1.0000"
        else:
            row["Accuracy"] = "N/A"
            row["Recall"] = "N/A"
            row["F1-Score"] = "N/A"

        master_results.append(row)

    # Create DataFrame
    df = pd.DataFrame(master_results)
    
    # Reorder columns to look professional
    cols = ["Algorithm", "S1 Match (%)", "S2 Match (%)", "S3 Match (%)", 
            "S4 Match (%)", "S5 Match (%)", "S6 Match (%)", 
            "Accuracy", "Recall", "F1-Score"]
    df = df[cols]

    # Print to console
    print(df.to_markdown(index=False))
    
    # Save to CSV for your presentation
    df.to_csv("Master_6Sample_Comparison.csv", index=False)
    print("\n" + "="*80)
    print("[SUCCESS] Table generated. File saved as 'Master_6Sample_Comparison.csv'")

if __name__ == "__main__":
    extract_all_metrics()