import numpy as np
import pandas as pd
from tslearn.clustering import KShape
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
from sklearn.metrics import silhouette_score
import io
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from kshape_utils import find_optimal_k_sbd, calculate_sbd_matrix, detect_shape_outliers, sbd_distance, davies_bouldin_sbd
except ImportError:
    print("Warning: kshape_utils not found, some features disabled")
    def find_optimal_k_sbd(X, k_range): return 3, {}, None
    def calculate_sbd_matrix(X): return None
    def detect_shape_outliers(X, **kwargs): return np.zeros(len(X), dtype=bool)
    def sbd_distance(x, y): return 0.0
    def davies_bouldin_sbd(X, l, c): return 0.0

def fix_ragged_arrays(X):
    """
    Ensure all time series have the same length and no NaNs.
    k-Shape requires fixed length input without NaNs.
    
    Strategy:
    1. Check for NaNs (often due to ragged csv read)
    2. Interpolate NaNs if they are sporadic.
    3. If series end in NaNs (padding), truncate to common valid length.
    """
    # 1. Check for NaNs
    if not np.isnan(X).any():
        return X
    
    print("Detected NaNs/Ragged data. Fixing...")
    
    # Simple strategy: Truncate to the column that has valid data for 90% of samples
    # Or, simpler: Interpolate row by row.
    
    X_fixed = X.copy()
    
    # 1. Fill internal NaNs with linear interpolation
    # dataframe iter is slow but robust
    for i in range(X_fixed.shape[0]):
        series = X_fixed[i]
        # if all nan, skip (it will be filtered by flat line check later or before)
        if np.all(np.isnan(series)):
            continue
            
        # Linear interpolate using pandas
        s = pd.Series(series)
        s_filled = s.interpolate(method='linear', limit_direction='both')
        X_fixed[i] = s_filled.values
        
    # 2. Check if any NaNs remain (e.g. all-NaN rows)
    # We leave them; they will be caught by flat/zero-var check shortly after.
    # Actually, we should replace remaining NaNs with 0 to prevent crashes before flat check
    X_fixed = np.nan_to_num(X_fixed, nan=0.0)
    
    return X_fixed

def classify_cluster_load_type(centroid_series: np.ndarray):
    """
    Classify the industrial load type based on the centroid shape.
    centroid_series: 1D array (normalized or original scale)
    """
    # Identify Peak Hour
    # Check for Base Load / Flat Shape (normalized)
    # Range of values: Max - Min. If small, it's flat.
    val_range = np.max(centroid_series) - np.min(centroid_series)
    
    # Argmax is just an index.
    # Identify Peak Hour/Index
    peak_index = np.argmax(centroid_series)
    n_timestamps = len(centroid_series)
    val_range = np.max(centroid_series) - np.min(centroid_series)
    
    # Robust Peak Hour Calculation (0-23 scale)
    if n_timestamps > 0:
        # Map index to 24h hour
        scaled_peak_hour = int((peak_index / n_timestamps) * 24)
    else:
        scaled_peak_hour = 0
        
    label = "Unknown"
    description = ""
    
    # --- Classification Logic ---
    # 1. Continuous Base Load
    # If the range of the centroids (in z-norm space) is small, it implies the original signal 
    # was relatively flat (or just noise around mean). 
    # Ideally we'd look at original magnitude, but we only have shape.
    # A distinct shape usually has a range > 2.0 (e.g. from -1 to +1 at least).
    # If range < 1.5, it's a weak shape -> Base Load candidate.
    
    if val_range < 1.5:
        label = "Continuous Base Load"
        description = "Flat consumption pattern with no significant peaks."
    else:
        # It has a shape. Classify by Peak Timing.
        if 22 <= scaled_peak_hour or scaled_peak_hour < 6:
            label = "Night / Off-Peak Load"
            description = f"Peak consumption occurs at night (~{scaled_peak_hour}:00)."
        elif 6 <= scaled_peak_hour < 14:
            label = "Shift-Based Load (Morning)"
            description = f"Peak usage aligns with morning shift (~{scaled_peak_hour}:00)."
        elif 14 <= scaled_peak_hour < 18:
            label = "Shift-Based Load (Afternoon)"
            description = f"Peak usage aligns with afternoon operations (~{scaled_peak_hour}:00)."
        elif 18 <= scaled_peak_hour < 22:
            label = "Peak-Intensive Load (Evening)"
            description = f"High demand during evening peak hours (~{scaled_peak_hour}:00)."
        else:
             label = "Shift-Based Load"
             description = f"Peak usage detected at ~{scaled_peak_hour}:00."

    return label, description, scaled_peak_hour

def improved_clustering(X, n_clusters=4, optimize_k=False, handle_outliers=True):
    """
    Improved k-Shape clustering with ragged data fix, robust preprocessing and labels.
    """
    # --- 0. Fix Ragged Data ---
    # Before anything, ensure strict numerical valid array
    X = fix_ragged_arrays(X)

    # --- 1. Robust Preprocessing ---
    # Filter out Zero Variance / Flat lines BEFORE normalization to avoid NaNs
    row_stds = np.std(X, axis=1).flatten()
    flat_mask = row_stds < 1e-6
    
    n_flat = np.sum(flat_mask)
    if n_flat > 0:
        print(f"Filtering {n_flat} flat/inactive series.")
        
    valid_mask = ~flat_mask
    X_valid = X[valid_mask]
    
    if X_valid.shape[0] < 2:
        return {"error": "Not enough valid (non-flat) data for clustering."}

    # --- 2. Normalization ---
    scaler = TimeSeriesScalerMeanVariance(mu=0., std=1.)
    X_normalized = scaler.fit_transform(X_valid)
    
    # Check for NaNs again just in case (e.g. short series)
    nan_mask = np.isnan(X_normalized).any(axis=(1, 2))
    if np.sum(nan_mask) > 0:
        print(f"Warning: Removed {np.sum(nan_mask)} series becoming NaN after normalization.")
        X_normalized = X_normalized[~nan_mask]
        
    if X_normalized.shape[0] < 2:
        return {"error": "Not enough valid data after normalization."}

    # --- 3. Outlier/Isolate Detection ---
    if handle_outliers:
        outlier_mask = detect_shape_outliers(X_normalized, threshold_percentile=98) 
        X_clean = X_normalized[~outlier_mask]
        n_outliers = np.sum(outlier_mask)
    else:
        X_clean = X_normalized
        n_outliers = 0

    if X_clean.shape[0] < n_clusters:
        n_clusters = max(2, X_clean.shape[0])

    # --- 4. Optimal k Selection ---
    dist_matrix = None
    if optimize_k:
        print("Optimizing k...")
        best_k, scores, dist_matrix = find_optimal_k_sbd(X_clean, k_range=range(2, 6))
        n_clusters = best_k
        print(f"Optimal k: {n_clusters}")
    
    # --- 5. Clustering (k-Shape) ---
    print(f"Running k-Shape (k={n_clusters})...")
    # Increased n_init to prevent local minima
    ks = KShape(n_clusters=n_clusters, verbose=True, random_state=42, n_init=10)
    y_pred = ks.fit_predict(X_clean)
    
    # --- 5.5 Checks for Identical Centroids ---
    # Calculate diversity of centroids
    centroids = ks.cluster_centers_
    # Pairwise distance between centroids
    if n_clusters > 1:
        c_dists = []
        c_flat = centroids.reshape(n_clusters, -1)
        for i in range(n_clusters):
            for j in range(i+1, n_clusters):
                c_dists.append(sbd_distance(c_flat[i], c_flat[j]))
        
        # If min distance is very small, centroids are identical
        min_c_dist = min(c_dists) if c_dists else 1.0
        if min_c_dist < 0.05:
            print(f"Warning: Found nearly identical centroids (min dist: {min_c_dist:.4f}). This indicates lack of pattern diversity.")
            # We could reduce k or retry, but for now we warn.
    
    # --- 6. Metrics ---
    if dist_matrix is None:
        dist_matrix = calculate_sbd_matrix(X_clean)
        
    try:
        sil_score = silhouette_score(dist_matrix, y_pred, metric='precomputed')
    except:
        sil_score = 0.0

    try:
        # Calculate Davies-Bouldin using SBD
        db_score = davies_bouldin_sbd(X_clean, y_pred, ks.cluster_centers_)
    except Exception as e:
        print(f"DB metric error: {e}")
        db_score = 0.0

    # --- 7. Prepare Results & Labels ---
    cluster_counts = {i: int(np.sum(y_pred == i)) for i in range(n_clusters)}
    
    insights = []
    
    # Only include non-empty clusters in the "Valid Clusters" list
    # Re-map valid cluster IDs to 0..N for clean frontend display
    valid_clusters_map = {} # old_id -> new_id
    valid_idx = 0
    final_centroids = []
    
    for i in range(n_clusters):
        count = cluster_counts[i]
        if count == 0:
            continue
            
        c_series = centroids[i].flatten()
        label, desc, peak_h = classify_cluster_load_type(c_series)
        
        valid_clusters_map[i] = valid_idx
        final_centroids.append(c_series.tolist())
        
        insights.append({
            "cluster_id": valid_idx, # New clean ID
            "original_id": i,
            "label": label,
            "description": desc,
            "peak_hour": peak_h,
            "count": count
        })
        valid_idx += 1
        
    # Append "Inactive" cluster info if any
    if n_flat > 0:
        insights.append({
            "cluster_id": -1,
            "label": "Inactive / Flat Load",
            "description": "Meters with zero or near-zero variance (constant consumption).",
            "peak_hour": 0,
            "count": int(n_flat)
        })
        
    # Remap labels to new IDs
    new_labels = []
    for l in y_pred:
        if l in valid_clusters_map:
            new_labels.append(valid_clusters_map[l])
        else:
            new_labels.append(-1) # Should not happen if count > 0 logic holds, effectively noise?
        
    results = {
        "n_clusters": valid_idx, # Only valid count
        "n_samples": X_clean.shape[0], # Count of CLUSTERED samples
        "n_flat": int(n_flat),
        "n_outliers": int(n_outliers),
        "metrics": {
            "silhouette_score_sbd": round(float(sil_score), 4),
            "davies_bouldin_sbd": round(float(db_score), 4),
            "inertia": 0.0 # Suppress misleading k-shape inertia
        },
        "labels": new_labels,
        "centroids": final_centroids,
        "insights": insights
    }
    
    return results

def process_and_cluster_improved(file_content: bytes, n_clusters: int = 4, optimize_k: bool = False):
    try:
        df = pd.read_csv(io.BytesIO(file_content))
    except Exception as e:
        return {"error": f"Failed to read CSV: {str(e)}"}
        
    df_numeric = df.select_dtypes(include=[np.number])
    if df_numeric.empty: return {"error": "No numeric data"}
    
    X = df_numeric.values
    # X might contain NaNs here from read_csv
    
    if X.ndim == 2:
        X = X_shaped = X.reshape((X.shape[0], X.shape[1], 1))
    else:
        X_shaped = X
        
    # Downsample if huge
    MAX_SAMPLES = 1000
    if X_shaped.shape[0] > MAX_SAMPLES:
        print(f"Downsampling from {X_shaped.shape[0]} to {MAX_SAMPLES} for performance.")
        indices = np.random.choice(X_shaped.shape[0], MAX_SAMPLES, replace=False)
        X_shaped = X_shaped[indices]

    results = improved_clustering(X_shaped, n_clusters=n_clusters, optimize_k=optimize_k, handle_outliers=True)
    return results
