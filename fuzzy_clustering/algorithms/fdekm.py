import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.cluster import KMeans
from ..models.autoencoder import AutoEncoder_DEKM, train_autoencoder_dekm
from ..utils.performance import timing_decorator, compute_distances_optimized, update_membership_optimized
from ..utils.learning import AdaptiveLearningRateScheduler, EarlyStoppingCriterion, adaptive_convergence_detection
from ..metrics.sklearn_metrics import calculate_sklearn_metrics
from ..metrics.fuzzy_metrics import calculate_custom_metrics


def compute_within_cluster_scatter(embeddings, labels, n_clusters):
    """
    Compute within-cluster scatter matrix efficiently.
    """
    n_samples, n_features = embeddings.shape
    Sw = np.zeros((n_features, n_features))

    for i in range(n_clusters):
        cluster_mask = (labels == i)
        if not np.any(cluster_mask):
            continue

        cluster_points = embeddings[cluster_mask]
        cluster_mean = np.mean(cluster_points, axis=0)

        # Vectorized computation of scatter matrix
        centered_points = cluster_points - cluster_mean
        Sw += centered_points.T @ centered_points

    return Sw


def compute_clustering_loss(embeddings, labels, centroids):
    """
    Compute clustering loss: sum of squared distances to assigned centroids
    """
    device = embeddings.device
    labels_tensor = torch.tensor(labels, dtype=torch.long, device=device)

    # Get assigned centroids for each point
    assigned_centroids = centroids[labels_tensor]

    # Compute squared distances
    distances = torch.sum((embeddings - assigned_centroids) ** 2, dim=1)

    return torch.mean(distances)


def initialize_fuzzy_membership(data, centroids, m):
    """
    Initialize fuzzy membership matrix with soft assignments
    """
    n_samples, n_features = data.shape
    n_clusters = centroids.shape[0]

    # Compute distances
    distances = np.zeros((n_samples, n_clusters))
    for j in range(n_clusters):
        distances[:, j] = np.sum((data - centroids[j]) ** 2, axis=1)

    # Avoid division by zero
    distances = np.maximum(distances, 1e-10)

    # Initialize with soft membership based on distances
    U = np.zeros((n_samples, n_clusters))
    for i in range(n_samples):
        for j in range(n_clusters):
            sum_term = np.sum((distances[i, j] / distances[i, :]) ** (2 / (m - 1)))
            U[i, j] = 1.0 / sum_term

    return U


@timing_decorator
def update_fuzzy_membership(data, centroids, m):
    """
    Optimized fuzzy membership matrix update using vectorized operations
    """
    # Use optimized distance computation
    distances = compute_distances_optimized(data, centroids)

    # Avoid division by zero
    distances = np.maximum(distances, 1e-10)

    # Use optimized membership update
    U = update_membership_optimized(distances, m)

    return U


def update_fuzzy_centroids(data, membership, m):
    """
    Update cluster centroids using weighted average
    """
    n_samples, n_features = data.shape
    n_clusters = membership.shape[1]

    centroids = np.zeros((n_clusters, n_features))
    for j in range(n_clusters):
        weights = membership[:, j] ** m
        centroids[j] = np.sum(weights.reshape(-1, 1) * data, axis=0) / np.sum(weights)

    return centroids


def compute_fcm_objective(data, membership, centroids, m):
    """
    Compute FCM objective function
    """
    n_samples, n_clusters = membership.shape
    objective = 0.0

    for i in range(n_samples):
        for j in range(n_clusters):
            distance = np.sum((data[i] - centroids[j]) ** 2)
            objective += (membership[i, j] ** m) * distance

    return objective


def compute_fuzzy_clustering_loss(embeddings, membership, centroids, m):
    """
    Compute fuzzy clustering loss for backpropagation
    """
    device = embeddings.device
    n_samples = embeddings.shape[0]
    n_clusters = centroids.shape[0]

    loss = 0.0
    for j in range(n_clusters):
        # Compute distances to centroid j
        distances = torch.sum((embeddings - centroids[j]) ** 2, dim=1)
        # Weight by membership values
        weights = membership[:, j] ** m
        loss += torch.sum(weights * distances)

    return loss / n_samples


def compute_structure_preservation_loss(embeddings, original_embeddings):
    """
    Compute structure preservation loss to maintain local structure
    """
    # Convert to tensor if needed
    if isinstance(original_embeddings, np.ndarray):
        original_tensor = torch.tensor(original_embeddings, dtype=torch.float32, device=embeddings.device)
    else:
        original_tensor = original_embeddings

    # Simple L2 loss to preserve structure
    return torch.norm(embeddings - original_tensor)


def run_fdekm(X_tensor, X_for_metrics, k=10, Iter=15, input_dim=None, hidden_dim_ae=10,
              m=2.0, alpha=1.0, beta=0.5, gamma=0.1, verbose=False):
    """
    Improved Fuzzy Deep Embedded K-Means (FDEKM) Algorithm

    Args:
        X_tensor: Input data tensor (N, D)
        X_for_metrics: Data for metric calculation (can be same as X_tensor)
        k: Number of clusters
        Iter: Number of FDEKM iterations
        input_dim: Input dimension (auto-detected if None)
        hidden_dim_ae: Latent dimension
        m: Fuzzifier parameter (m > 1)
        alpha: Weight for reconstruction loss
        beta: Weight for fuzzy clustering loss
        gamma: Weight for structure preservation loss
        verbose: Print progress
    """
    if X_tensor.shape[0] == 0:
        print("Error: FDEKM input tensor is empty.")
        return np.array([]), np.array([]), np.array([]), np.array([]), {}

    if input_dim is None:
        input_dim = X_tensor.shape[1]

    if X_tensor.shape[0] < k:
        print(f"Warning: FDEKM num_samples ({X_tensor.shape[0]}) < k ({k}). Reducing k.")
        k = max(1, X_tensor.shape[0])

    # Initialize improved autoencoder
    model = AutoEncoder_DEKM(input_dim=input_dim, hidden_dim_ae=hidden_dim_ae)

    # Enhanced pretraining
    if verbose:
        print("Starting FDEKM autoencoder pretraining...")
    train_autoencoder_dekm(model, X_tensor, epochs=100, verbose=verbose)

    # Initialize variables
    H_np_final = None
    U_final = None
    V_final = None
    best_loss = float('inf')

    for it in range(Iter):
        model.eval()
        with torch.no_grad():
            _, H = model(X_tensor)
            H_np = H.numpy()
        
        if H_np.shape[0] == 0:
            print(f"FDEKM Iter {it+1}: H_np is empty. Skipping iteration.")
            continue
        
        actual_k = min(k, H_np.shape[0])
        if actual_k < 1:
            print(f"FDEKM Iter {it+1}: actual_k is {actual_k}. Skipping iteration.")
            continue

        # Initialize cluster centers using K-means
        kmeans = KMeans(n_clusters=actual_k, init='k-means++', n_init=10, random_state=42)
        try:
            kmeans.fit(H_np)
            V = kmeans.cluster_centers_
        except Exception as e:
            print(f"FDEKM Iter {it+1}: K-means initialization failed: {e}. Skipping iteration.")
            continue

        # Initialize membership matrix U
        U = np.random.rand(H_np.shape[0], actual_k)
        U = U / np.sum(U, axis=1, keepdims=True)

        # Enhanced Fuzzy C-Means clustering
        try:
            # Initialize fuzzy membership matrix with soft assignments
            U = initialize_fuzzy_membership(H_np, V, m)

            # Enhanced FCM iterations with better convergence
            prev_objective = float('inf')
            max_fuzzy_iter = 50
            for fuzzy_iter in range(max_fuzzy_iter):
                U_old = U.copy()

                # Update membership matrix with numerical stability
                U = update_fuzzy_membership(H_np, V, m)

                # Update centroids with weighted average
                V = update_fuzzy_centroids(H_np, U, m)

                # Calculate objective function for convergence check
                current_objective = compute_fcm_objective(H_np, U, V, m)

                # Check convergence
                if abs(prev_objective - current_objective) < 1e-6:
                    if verbose:
                        print(f"  FDEKM FCM converged at iteration {fuzzy_iter+1}")
                    break

                if np.allclose(U, U_old, atol=1e-6):
                    if verbose:
                        print(f"  FDEKM FCM converged (parameters) at iteration {fuzzy_iter+1}")
                    break

                prev_objective = current_objective

        except Exception as e:
            print(f"FDEKM Iter {it+1}: Enhanced FCM failed: {e}. Using basic FCM.")
            # Fallback to basic FCM if enhanced version fails
            U = np.random.rand(H_np.shape[0], actual_k)
            U = U / np.sum(U, axis=1, keepdims=True)

        # Joint optimization with improved fuzzy constraints
        V_tensor = torch.tensor(V, dtype=torch.float32, device=X_tensor.device)
        U_tensor = torch.tensor(U, dtype=torch.float32, device=X_tensor.device)

        optimizer_joint = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

        model.train()
        for epoch in range(5):  # Joint training epochs
            optimizer_joint.zero_grad()

            # Forward pass
            reconstructed, embeddings = model(X_tensor)

            # Reconstruction loss
            loss_recon = nn.MSELoss()(reconstructed, X_tensor)

            # Fuzzy clustering loss (improved)
            loss_fuzzy = compute_fuzzy_clustering_loss(embeddings, U_tensor, V_tensor, m)

            # Structure preservation loss
            loss_structure = compute_structure_preservation_loss(embeddings, H_np)

            # Combined loss with proper weighting
            total_loss = alpha * loss_recon + beta * loss_fuzzy + gamma * loss_structure

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer_joint.step()

            if epoch == 4:  # Store final loss
                final_loss = total_loss.item()

        H_np_final = H_np
        U_final = U
        V_final = V

        if verbose:
            print(f"FDEKM Iteration {it+1}/{Iter} completed. Loss: {final_loss:.6f}")

    # Final evaluation and metrics calculation
    metrics = {}
    if U_final is not None and H_np_final is not None and H_np_final.shape[0] > 0:
        # Get hard labels from fuzzy membership
        labels = np.argmax(U_final, axis=1)

        # Calculate metrics on latent space
        metrics = calculate_sklearn_metrics(H_np_final, labels)

        if H_np_final.shape[0] > 1 and len(np.unique(labels)) > 1:
            # Calculate fuzzy clustering specific metrics
            metrics.update(calculate_custom_metrics(H_np_final, U_final, V_final, m=m))

            # Add FDEKM-specific metrics
            metrics['fuzzy_partition_coefficient'] = np.mean(np.sum(U_final ** 2, axis=1))
            metrics['fuzzy_partition_entropy'] = -np.mean(np.sum(U_final * np.log(U_final + 1e-10), axis=1))
            metrics['final_objective'] = compute_fcm_objective(H_np_final, U_final, V_final, m)

    else:
        # Fallback for failed cases
        labels = np.array([])
        H_np_final = np.array([])
        U_final = np.array([])
        V_final = np.array([])
        metrics = {
            'silhouette': np.nan, 'calinski_harabasz': np.nan, 'davies_bouldin': np.nan,
            'pci': np.nan, 'fhv': np.nan, 'xbi': np.nan,
            'fuzzy_partition_coefficient': np.nan, 'fuzzy_partition_entropy': np.nan,
            'final_objective': np.nan
        }

    if verbose:
        print(f"FDEKM completed. Final metrics: {metrics}")

    return labels, H_np_final, U_final, V_final, metrics
