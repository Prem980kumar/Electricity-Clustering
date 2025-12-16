import numpy as np
import pandas as pd
from tslearn.clustering import KShape
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
import io

def process_and_cluster(file_content: bytes, n_clusters: int = 4):
    """
    Reads CSV content, preprocesses it, and performs k-Shape clustering.
    """
    # Load Data
    # Assuming CSV has timestamps as columns or rows. 
    # Based on the user request "dataset with fields attacheched", 
    # we'll assume a standard format where rows are time series or columns are.
    # Let's assume rows are samples and columns are time steps for now, 
    # or we will transpose if needed. 
    # The notebook loaded .npy files.
    
    try:
        df = pd.read_csv(io.BytesIO(file_content))
    except Exception as e:
        return {"error": f"Failed to read CSV: {str(e)}"}

    # Basic preprocessing: Drop non-numeric columns if any, or assume all are numeric
    # For simplicity, select only numeric columns
    df_numeric = df.select_dtypes(include=[np.number])
    
    if df_numeric.empty:
         return {"error": "No numeric data found in CSV"}

    X = df_numeric.values
    
    # Fill NaNs
    X = np.nan_to_num(X)

    # Reshape for tslearn: (n_samples, n_timestamps, 1)
    # If the data is (n_timestamps, n_samples), we might need to transpose.
    # Usually clustering is done on samples (e.g. different meters).
    # We assume shape (n_samples, n_timestamps).
    
    if X.ndim == 2:
        X = X.reshape((X.shape[0], X.shape[1], 1))
    
    print(f"Data shape before clustering: {X.shape}")

    # OPTIMIZATION: If dataset is too large, downsample for performance
    MAX_SAMPLES = 500
    if X.shape[0] > MAX_SAMPLES:
        print(f"Downsampling from {X.shape[0]} to {MAX_SAMPLES} samples for performance.")
        indices = np.random.choice(X.shape[0], MAX_SAMPLES, replace=False)
        X = X[indices]
    
    # Scaling
    print("Scaling data...")
    X_scaled = TimeSeriesScalerMeanVariance().fit_transform(X)
    
    # Clustering
    print(f"Starting k-Shape clustering with {n_clusters} clusters...")
    ks = KShape(n_clusters=n_clusters, verbose=True, random_state=42)
    y_pred = ks.fit_predict(X_scaled)
    print("Clustering complete.")
    
    # Centroids
    centroids = ks.cluster_centers_
    
    # Prepare results
    # We want to return:
    # 1. Cluster assignments for each index
    # 2. Centroid data for plotting
    # 3. Counts per cluster
    
    cluster_counts = {}
    for i in range(n_clusters):
        count = int(np.sum(y_pred == i))
        cluster_counts[i] = count

    # Format centroids for JSON
    # centroids shape: (n_clusters, n_timestamps, 1) -> (n_clusters, n_timestamps)
    centroids_list = centroids.reshape(n_clusters, -1).tolist()
    
    # Sanitize centroids: Replace NaN with None (which becomes null in JSON)
    centroids_list = [[(x if not np.isnan(x) else 0.0) for x in cluster] for cluster in centroids_list]

    # Calculate Insights
    insights = []
    for i in range(n_clusters):
        centroid_series = centroids[i].flatten()
        
        # Handle empty clusters or all-NaN centroids
        if np.all(np.isnan(centroid_series)):
             peak_hour = 0
             avg_distance = 0.0
        else:
            # Replace NaNs with 0 for calculation purposes if any remain
            centroid_series_clean = np.nan_to_num(centroid_series)
            peak_hour = int(np.argmax(centroid_series_clean))
            
            # Calculate compactness (average distance to centroid)
            cluster_mask = (y_pred == i)
            if np.sum(cluster_mask) > 0:
                cluster_samples = X_scaled[cluster_mask].reshape(-1, X.shape[1])
                # Euclidean distance
                distances = np.linalg.norm(cluster_samples - centroid_series_clean, axis=1)
                avg_distance = float(np.mean(distances))
            else:
                avg_distance = 0.0
            
        insights.append({
            "cluster_id": i,
            "peak_hour": peak_hour,
            "compactness": round(avg_distance, 4) if not np.isnan(avg_distance) else 0.0,
            "count": cluster_counts[i]
        })

    # Calculate Clustering Metrics (Accuracy proxies)
    from sklearn.metrics import silhouette_score, davies_bouldin_score
    
    # Silhouette Score requires at least 2 clusters and > 1 sample
    if n_clusters > 1 and X.shape[0] > n_clusters:
        try:
            # Use a subset for silhouette if data is too large to speed up
            if X_scaled.shape[0] > 1000:
                indices_metric = np.random.choice(X_scaled.shape[0], 1000, replace=False)
                X_metric = X_scaled[indices_metric].reshape(1000, -1)
                y_metric = y_pred[indices_metric]
            else:
                X_metric = X_scaled.reshape(X_scaled.shape[0], -1)
                y_metric = y_pred
                
            sil_score = float(silhouette_score(X_metric, y_metric))
            db_score = float(davies_bouldin_score(X_metric, y_metric))
        except Exception as e:
            print(f"Metric calculation error: {e}")
            sil_score = 0.0
            db_score = 0.0
    else:
        sil_score = 0.0
        db_score = 0.0

    return {
        "cluster_counts": cluster_counts,
        "centroids": centroids_list,
        "labels": y_pred.tolist(),
        "n_samples": X.shape[0],
        "n_timestamps": X.shape[1],
        "insights": insights,
        "metrics": {
            "silhouette_score": round(sil_score, 4),
            "davies_bouldin_score": round(db_score, 4),
            "inertia": round(ks.inertia_, 4)
        }
    }
