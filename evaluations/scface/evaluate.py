import numpy as np
from collections import defaultdict


def evaluate(features, labels, types, cameras, distances):
    """
    Evaluate SCFace identification protocol.

    Args:
        features: numpy array of normalized embeddings (N, embedding_dim)
        labels: numpy array of identity labels (N,)
        types: list of 'gallery' or 'probe' (N,)
        cameras: list of camera names like 'frontal', 'cam1', ..., 'cam8' (N,)
        distances: list of distance values '1', '2', '3' or '' for gallery (N,)

    Returns:
        dict: Rank-1 identification rates broken down by distance, camera, and overall
    """

    # Separate gallery and probe
    gallery_mask = np.array([t == 'gallery' for t in types])
    probe_mask = np.array([t == 'probe' for t in types])

    gallery_features = features[gallery_mask]
    gallery_labels = labels[gallery_mask]

    probe_features = features[probe_mask]
    probe_labels = labels[probe_mask]
    probe_cameras = [cameras[i] for i in range(len(cameras)) if probe_mask[i]]
    probe_distances = [distances[i] for i in range(len(distances)) if probe_mask[i]]

    # Compute similarity matrix: probes x gallery
    # Using cosine similarity (features should already be normalized)
    score_mat = np.dot(probe_features, gallery_features.T)

    # Find the gallery index with highest similarity for each probe
    top1_indices = np.argmax(score_mat, axis=1)
    predicted_labels = gallery_labels[top1_indices]

    # Overall Rank-1 IR
    correct = predicted_labels == probe_labels

    # Store results
    results = {}

    # Overall performance
    results['rank1_overall'] = np.mean(correct) * 100

    # Break down by distance
    distance_results = defaultdict(list)
    for i, (dist, is_correct) in enumerate(zip(probe_distances, correct)):
        if dist:  # Not empty string
            distance_results[dist].append(is_correct)

    for dist in sorted(distance_results.keys()):
        results[f'rank1_dist{dist}'] = np.mean(distance_results[dist]) * 100

    # Average across distances
    if len(distance_results) > 0:
        results['rank1_dist_avg'] = np.mean([results[f'rank1_dist{d}'] for d in sorted(distance_results.keys())])

    # Break down by camera
    camera_results = defaultdict(list)
    for i, (cam, is_correct) in enumerate(zip(probe_cameras, correct)):
        camera_results[cam].append(is_correct)

    for cam in sorted(camera_results.keys()):
        results[f'rank1_{cam}'] = np.mean(camera_results[cam]) * 100

    # Average across cameras
    if len(camera_results) > 0:
        results['rank1_cam_avg'] = np.mean([results[f'rank1_{cam}'] for cam in sorted(camera_results.keys())])

    # Combined breakdown by camera and distance
    camera_distance_results = defaultdict(list)
    for i, (cam, dist, is_correct) in enumerate(zip(probe_cameras, probe_distances, correct)):
        if dist:  # Not empty string
            key = f"{cam}_dist{dist}"
            camera_distance_results[key].append(is_correct)

    for key in sorted(camera_distance_results.keys()):
        results[f'rank1_{key}'] = np.mean(camera_distance_results[key]) * 100

    return results
