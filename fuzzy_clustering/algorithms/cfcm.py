import numpy as np
from sklearn.cluster import KMeans
from ..utils.performance import timing_decorator, compute_distances_optimized
from ..metrics.sklearn_metrics import calculate_sklearn_metrics
from ..metrics.fuzzy_metrics import calculate_custom_metrics


@timing_decorator
def compute_distances_cfcm(data, centers):
    """Optimized computation of squared Euclidean distances using vectorized operations."""
    # Use the optimized distance computation function
    return compute_distances_optimized(data, centers)


def initialize_feature_weights(data, n_features):
    """
    Initialize adaptive feature weights based on data variance
    """
    # Calculate feature variances
    feature_variances = np.var(data, axis=0)

    # Normalize variances to get weights (higher variance = higher weight)
    feature_weights = feature_variances / (np.sum(feature_variances) + 1e-10)

    # Ensure minimum weight to avoid zero weights
    feature_weights = np.maximum(feature_weights, 0.1 / n_features)

    # Normalize to sum to 1
    feature_weights = feature_weights / np.sum(feature_weights)

    return feature_weights.reshape(1, -1)


def update_cfcm_membership(data, centers, feature_weights, beta, u_old):
    """
    Improved CFCM membership update with better numerical stability
    """
    n_samples, n_features = data.shape
    n_clusters = centers.shape[0]

    distances = compute_distances_cfcm(data, centers)
    distances = np.maximum(distances, 1e-10)

    u_new = np.zeros((n_samples, n_clusters))

    for i in range(n_samples):
        for j in range(n_clusters):
            # Standard FCM term
            sum_term = np.sum((distances[i, j] / distances[i, :]))
            if sum_term == 0:
                sum_term = 1e-10
            fcm_term = 1.0 / sum_term

            # Collaborative term
            collab_numerator = beta * np.sum(feature_weights * (u_old[i, j] ** 2))
            collab_denominator = 1 + beta * (n_features - 1)
            collab_term = collab_numerator / max(collab_denominator, 1e-10)

            u_new[i, j] = fcm_term * (1 - collab_term) + collab_term

    # Normalize to ensure sum = 1 for each sample
    row_sums = np.sum(u_new, axis=1, keepdims=True)
    row_sums = np.maximum(row_sums, 1e-10)
    u_new = u_new / row_sums

    return u_new


def update_cfcm_centers(data, u, feature_weights, beta, m=2.0):
    """
    Update CFCM cluster centers with collaborative terms
    
    Fixed bugs:
    1. The denominator should NOT include beta * sum(feature_weights)
    2. Must use u^m (membership raised to fuzzifier power m), not just u
    
    Standard FCM formula: v_j = sum(u_ij^m * x_i) / sum(u_ij^m)
    """
    n_samples, n_features = data.shape
    n_clusters = u.shape[1]

    centers_new = np.zeros((n_clusters, n_features))

    for j in range(n_clusters):
        # FIXED: Added m exponent to membership values
        numerator = np.sum((u[:, j] ** m).reshape(-1, 1) * data, axis=0)
        denominator = np.sum(u[:, j] ** m)
        centers_new[j] = numerator / max(denominator, 1e-10)

    return centers_new


def update_feature_weights(data, u, centers, current_weights):
    """
    Update feature weights based on clustering quality
    """
    n_samples, n_features = data.shape
    n_clusters = u.shape[1]

    # Calculate feature importance based on within-cluster variance
    feature_importance = np.zeros(n_features)

    for j in range(n_clusters):
        cluster_weights = u[:, j]
        weighted_mean = np.sum(cluster_weights.reshape(-1, 1) * data, axis=0) / np.sum(cluster_weights)

        for f in range(n_features):
            variance = np.sum(cluster_weights * (data[:, f] - weighted_mean[f]) ** 2) / np.sum(cluster_weights)
            feature_importance[f] += 1.0 / (variance + 1e-10)  # Inverse variance

    # Normalize and smooth with current weights
    feature_importance = feature_importance / np.sum(feature_importance)
    alpha = 0.7  # Smoothing factor
    new_weights = alpha * current_weights.flatten() + (1 - alpha) * feature_importance

    # Ensure minimum weight
    new_weights = np.maximum(new_weights, 0.01 / n_features)
    new_weights = new_weights / np.sum(new_weights)

    return new_weights.reshape(1, -1)


def compute_cfcm_objective(data, u, centers, feature_weights, beta):
    """
    Compute CFCM objective function
    
    The objective combines:
    1. Standard FCM term: sum of squared weighted distances
    2. Collaborative regularization: encourages feature collaboration
    """
    n_samples, n_features = data.shape
    n_clusters = u.shape[1]

    objective = 0.0

    # Standard FCM term: J_FCM = sum_i sum_j u_ij^2 * ||x_i - v_j||^2
    for i in range(n_samples):
        for j in range(n_clusters):
            distance_sq = np.sum((data[i] - centers[j]) ** 2)
            objective += (u[i, j] ** 2) * distance_sq

    # Collaborative regularization term (optional - can be disabled by setting beta=0)
    # This term encourages collaboration between features
    if beta > 0:
        for i in range(n_samples):
            for j in range(n_clusters):
                collab_term = beta * np.sum(feature_weights * (u[i, j] ** 2))
                objective += collab_term

    return objective


def run_cfcm(data_input, n_clusters, beta=1.0, max_iter=100, tol=1e-6, random_state=42, verbose=False):
    """
    Improved Collaborative Fuzzy C-Means (CFCM) Algorithm

    Args:
        data_input: Input data (n_samples, n_features)
        n_clusters: Number of clusters
        beta: Collaboration parameter (controls feature interaction)
        max_iter: Maximum iterations
        tol: Convergence tolerance
        random_state: Random seed
        verbose: Print progress
    """
    if data_input is None or data_input.shape[0] == 0:
        print("Error: CFCM input data is empty.")
        return np.array([]), np.array([[]]), np.array([[]]), {}

    if data_input.shape[0] < n_clusters:
        print(f"Warning: CFCM n_samples ({data_input.shape[0]}) < n_clusters ({n_clusters}). Reducing n_clusters.")
        n_clusters = max(1, data_input.shape[0])
    if n_clusters == 0:
        n_clusters = 1

    np.random.seed(random_state)
    n_samples, n_features = data_input.shape

    # Better initialization using K-means++
    try:
        kmeans_init = KMeans(n_clusters=n_clusters, init='k-means++', n_init=10, random_state=random_state)
        kmeans_init.fit(data_input)
        centers = kmeans_init.cluster_centers_

        # Initialize membership matrix based on distances to initial centroids
        distances = compute_distances_cfcm(data_input, centers)
        distances = np.maximum(distances, 1e-10)

        u = np.zeros((n_samples, n_clusters))
        for i in range(n_samples):
            for j in range(n_clusters):
                sum_term = np.sum((distances[i, j] / distances[i, :]) ** 1.0)  # m=2 equivalent
                u[i, j] = 1.0 / sum_term

    except Exception as e:
        print(f"Warning: K-means++ initialization failed: {e}. Using random initialization.")
        # Fallback to random initialization
        u = np.random.rand(n_samples, n_clusters)
        row_sums_u = np.sum(u, axis=1, keepdims=True)
        row_sums_u[row_sums_u == 0] = 1
        u /= row_sums_u

        # Random center initialization
        initial_center_indices = np.random.choice(n_samples, n_clusters, replace=False)
        centers = data_input[initial_center_indices]

    # Initialize adaptive feature weights
    feature_weights = initialize_feature_weights(data_input, n_features)
    
    # Main CFCM iteration loop
    prev_objective = float('inf')

    for iteration in range(max_iter):
        u_old = u.copy()
        centers_old = centers.copy()

        # Update membership matrix with improved collaborative terms
        u = update_cfcm_membership(data_input, centers, feature_weights, beta, u_old)

        # Update cluster centers
        centers = update_cfcm_centers(data_input, u, feature_weights, beta, m=2.0)

        # Update feature weights adaptively (optional enhancement)
        if iteration % 10 == 0:  # Update weights every 10 iterations
            feature_weights = update_feature_weights(data_input, u, centers, feature_weights)

        # Calculate objective function for convergence check
        current_objective = compute_cfcm_objective(data_input, u, centers, feature_weights, beta)

        # Check convergence
        if iteration > 0:
            if abs(prev_objective - current_objective) < tol:
                if verbose:
                    print(f"CFCM converged (objective) at iteration {iteration+1}/{max_iter}")
                break

            if (np.max(np.abs(u - u_old)) < tol and
                np.max(np.abs(centers - centers_old)) < tol):
                if verbose:
                    print(f"CFCM converged (parameters) at iteration {iteration+1}/{max_iter}")
                break

        prev_objective = current_objective

        if verbose and (iteration + 1) % 20 == 0:
            print(f"CFCM Iteration {iteration+1}/{max_iter}, Objective: {current_objective:.6f}")
    
    # Final evaluation and metrics calculation
    labels = np.argmax(u, axis=1)
    metrics = calculate_sklearn_metrics(data_input, labels)

    if data_input.shape[0] > 1 and centers.shape[0] > 0 and u.shape[1] > 0:
        # Calculate fuzzy clustering metrics (using m=2 as standard)
        metrics.update(calculate_custom_metrics(data_input, u, centers, m=2.0))

        # Add CFCM-specific metrics
        metrics['cfcm_objective'] = compute_cfcm_objective(data_input, u, centers, feature_weights, beta)
        metrics['collaboration_strength'] = beta
        metrics['feature_weight_entropy'] = -np.sum(feature_weights * np.log(feature_weights + 1e-10))
        metrics['membership_concentration'] = np.mean(np.max(u, axis=1))

    if verbose:
        print(f"CFCM processing complete. Final metrics: {metrics}")

    return labels, u, centers, metrics
