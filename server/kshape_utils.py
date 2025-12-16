import numpy as np
import pandas as pd
from tslearn.clustering import KShape
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.spatial.distance import cdist
from joblib import Parallel, delayed

def sbd_distance(x, y):
    """
    Calculate Shape-Based Distance (SBD) between two time series.
    SBD ranges from 0 to 2.
    0 means identical shape.
    
    x, y: 1D numpy arrays
    """
    # Ensure inputs are 1D
    x = x.flatten()
    y = y.flatten()
    
    # FFT based cross correlation is faster for large signals
    # But for short signals, standard correlate is fine.
    # tslearn uses a specific normalization.
    # We assume x and y are already z-normalized (mean 0, std 1)
    
    # KShape metric: 
    # NBD = 1 - max(NCC)
    # where NCC is normalized cross correlation.
    
    if len(x) != len(y):
        # Handle length mismatch if necessary, or error
        return 2.0
    
    m = len(x)
    
    # This implementation aligns with how KShape conceptually works
    # Computes cross-correlation
    # We use numpy/scipy correlate
    # Mode='full' returns convolution of size m+n-1
    cc = np.correlate(x, y, mode='full')
    
    # Look for the max correlation
    # For z-normalized vectors, the denominator of NCC is m usually?
    # Actually, KShape paper: NBD(x,y) = 1 - max_w ( (x * y_w) / sqrt(|x|^2 |y|^2) )
    # If x, y are z-normalized: |x|^2 approx m, |y|^2 approx m.
    # So denominator is approx m.
    
    # Strict calculation of norms to be safe:
    norm_x = np.linalg.norm(x)
    norm_y = np.linalg.norm(y)
    
    if norm_x == 0 or norm_y == 0:
        return 2.0
        
    ncc = cc / (norm_x * norm_y)
    max_ncc = np.max(ncc)
    
    return 1.0 - max_ncc

def calculate_sbd_matrix(X):
    """
    Compute pairwise SBD distance matrix.
    X: (n_samples, n_timestamps, 1) or (n_samples, n_timestamps)
    """
    n_samples = X.shape[0]
    # Resize to 2D
    X_flat = X.reshape(n_samples, -1)
    
    # Use parallel processing for speed if dataset is large, 
    # but for simplicity and compatibility, we might do a simple loop or use cdist with custom metric.
    # cdist with custom metric can be slow in python.
    
    # Optimization: If n_samples is small (<1000), basic double loop is likely okay-ish, or specialized vectorization.
    # For a real robust implementation, we would want to optimize this.
    # Let's try to use scikit-learn's pairwise_distances logic or just a simple reliable implementation.
    
    # For < 500 samples (as we downsample), a double loop is roughly 250,000 ops * FFT cost.
    # SBD is relatively cheap.
    
    dists = np.zeros((n_samples, n_samples))
    for i in range(n_samples):
        for j in range(i+1, n_samples):
            d = sbd_distance(X_flat[i], X_flat[j])
            dists[i, j] = d
            dists[j, i] = d
    return dists

def find_optimal_k_sbd(X_scaled, k_range=range(2, 8)):
    """
    Find optimal k using SBD-based Silhouette Score.
    """
    # 1. Precompute Distance Matrix using SBD
    # This ensures the silhouette score reflects the actual optimization objective of KShape
    print(f"Computing SBD distance matrix for {X_scaled.shape[0]} samples...")
    dist_matrix = calculate_sbd_matrix(X_scaled)
    
    scores = {}
    best_k = 2
    best_score = -1
    
    for k in k_range:
        # Run K-Shape
        ks = KShape(n_clusters=k, verbose=False, random_state=42)
        y_pred = ks.fit_predict(X_scaled)
        
        # Calculate silhouette score using the PRECOMPUTED shape-based distance matrix
        # 'precomputed' tells sklearn to use the matrix as distances
        try:
            score = silhouette_score(dist_matrix, y_pred, metric='precomputed')
        except Exception as e:
            print(f"Error calculating silhouette for k={k}: {e}")
            score = -1
            
        scores[k] = score
        print(f"k={k}, SBD-Silhouette={score:.4f}")
        
        if score > best_score:
            best_score = score
            best_k = k
            
    return best_k, scores, dist_matrix

def detect_shape_outliers(X_scaled, threshold_percentile=95):
    """
    Detect outliers based on average SBD distance to other series.
    'Isolate' detection: Series that don't look like others.
    """
    # Simply using the distance matrix sum
    # If a series has very high average distance to everyone else, it's an outlier.
    
    # We might not want to compute the full matrix if N is huge.
    # But we assume N is handled/downsampled.
    
    dist_matrix = calculate_sbd_matrix(X_scaled)
    avg_dist = np.mean(dist_matrix, axis=1)
    
    threshold = np.percentile(avg_dist, threshold_percentile)
    outliers = avg_dist > threshold
    
    print(f"Detected {np.sum(outliers)} shape outliers (Threshold: {threshold:.4f})")
    
    # Invert mask (True = Keep, False = Outlier) - wait, typically mask is True for outliers.
    return outliers

def davies_bouldin_sbd(X_scaled, labels, centroids):
    """
    Compute Davies-Bouldin Index using SBD.
    Lower is better.
    """
    n_clusters = len(centroids)
    if n_clusters < 2:
        return 0.0
        
    # 1. Compute Intra-cluster dispersion (S_i)
    # Average distance of all points in cluster i to centroid i
    dispersion = np.zeros(n_clusters)
    X_flat = X_scaled.reshape(X_scaled.shape[0], -1)
    centroids_flat = np.array(centroids).reshape(n_clusters, -1)
    
    for i in range(n_clusters):
        cluster_mask = (labels == i)
        if np.sum(cluster_mask) == 0:
            dispersion[i] = 0.0
            continue
            
        cluster_points = X_flat[cluster_mask]
        centroid = centroids_flat[i]
        
        # Calculate SBD distances for this cluster
        dists = []
        for point in cluster_points:
            dists.append(sbd_distance(point, centroid))
            
        dispersion[i] = np.mean(dists)
        
    # 2. Compute Separation measure (M_ij)
    # Distance between centroids i and j
    # And compute R_ij
    db_values = []
    
    for i in range(n_clusters):
        max_val = -1.0
        for j in range(n_clusters):
            if i == j:
                continue
                
            dist_ij = sbd_distance(centroids_flat[i], centroids_flat[j])
            
            if dist_ij == 0:
                val = 0.0 # Should not happen if centroids distinct
            else:
                val = (dispersion[i] + dispersion[j]) / dist_ij
                
            if val > max_val:
                max_val = val
        
        if max_val != -1.0:
            db_values.append(max_val)
            
    return np.mean(db_values) if db_values else 0.0
