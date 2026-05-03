Algorithms used in app_v2:

First-Order Numerical Derivative (np.diff): Removes baseline drift and vertical offsets by calculating the slope of the spectral curves.

Cosine Similarity (Normalized Dot Product): Measures the angular correlation between vectors to identify fingerprints regardless of sample concentration.

1-Nearest Neighbor (1-NN): A pattern recognition logic that classifies a sample based on its single most similar match in the reference library.

Principal Component Analysis (PCA): A dimensionality reduction technique that compresses hundreds of wavelengths into a 2D map for cluster visualization.

Z-Score Standardization (StandardScaler): Normalizes all wavelengths to a common scale so that high-intensity peaks do not unfairly dominate the model.

Leave-One-Out Cross-Validation (LOOCV): A rigorous validation framework that hides one sample at a time to test the model's predictive reliability on small datasets.
