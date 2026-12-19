"""Davies–Bouldin score utilities for pantype clustering analysis."""

import numpy as np
import torch

# from sklearn.metrics import pairwise_distances


def db_score(
    z: np.ndarray, pantypes: np.ndarray, sim_scores: np.ndarray
) -> tuple[float, list[int]]:
    """
    Function for computing Davies–Bouldin (DB) scores of pantypes.
    The function assigns observations to their closest pantype based on maximal similarity scores.
    The function also handles pantype pruning, if necessary.


    Parameters
    ----------
    z : 'np.array' of shape [n_obs,n_latent_dim]
        Array of latent space coordinates for all observations

    pantypes : 'np.array' of shape [n_protos,n_latent_dim]
        Array of latent space coordinates for all pantypes

    sim_scores : 'np.array' of shape [n_obs,n_protos]
        Array of similarity scores for observations.
        Each observation has a similarity score with all pantypes.

    Returns
    ---------
    score : 'float'
        The DB score.

    ood_protos_idx : 'list'
        Indicies of pantypes with no maximal similarity score in the latent space.

    """

    # Computing proximity to pantypes
    n_protos = len(pantypes)
    prox_vectors = np.zeros([len(sim_scores), n_protos])
    for i in range(len(sim_scores)):
        prox_vectors[i] = np.where(sim_scores[i] == np.max(sim_scores[i]), 1, 0)

    # Finding pantype labels based on maximal similarity
    labels = []
    for i in range(len(z)):
        labels.append(np.argmax(prox_vectors[i]))

    idx_assigned_proto_k_list = []
    n_assigned_proto_k = []
    # Computing average intra cluster distance (Cluster diameter)
    d_avg_intra_k = np.zeros([n_protos])
    for k in range(n_protos):
        # The k'th proto
        pantype_k = pantypes[k]

        # Finding the observations assigned to proto k
        idx_assigned_proto_k = np.where(np.array(labels) == k)[0]
        idx_assigned_proto_k_list.append(idx_assigned_proto_k)
        z_assigned_proto_k = z[idx_assigned_proto_k]
        n_assigned_proto_k.append(len(idx_assigned_proto_k))

        # Computing the intra cluster distance (cluster diameter as average of intra cluster dist)
        d = torch.cdist(torch.tensor(z_assigned_proto_k), torch.tensor(pantype_k[None, :]), p=2)
        d_avg_intra_k[k] = torch.mean(d)

        ood_protos_idx = []

    # Checking if any pantypes have no maximal similarity score for the observations.
    if sum(np.isnan(d_avg_intra_k)) > 0:
        ood_protos_idx = list(np.argwhere(np.isnan(d_avg_intra_k)).flatten())
        # print("\nSome pantypes have 0 observations assigned to them")
        # print(f"Pruning these pantypes (pruned proto indicies: {ood_protos_idx})")
        p_elim_idx = ood_protos_idx  # Indicies of protos to eliminate
        n_protos_pt = pantypes.shape[0]  # Total number of protos currently in model
        p_remain_full = list(
            range(0, n_protos_pt)
        )  # List of indicies for all current protos in model
        p_remain_idx = list(
            np.delete(p_remain_full, p_elim_idx)
        )  # List of indicies for protos after elimination

        # Eliminating OOD pantypes
        pantypes = pantypes[p_remain_idx]
        sim_scores = sim_scores[:, p_remain_idx]

        # Computing proximity to pantypes
        n_protos = len(pantypes)
        prox_vectors = np.zeros([len(sim_scores), n_protos])
        for i in range(len(sim_scores)):
            prox_vectors[i] = np.where(sim_scores[i] == np.max(sim_scores[i]), 1, 0)

        # Finding pantype labels based on maximal similarity
        labels = []
        for i in range(len(z)):
            labels.append(np.argmax(prox_vectors[i]))

        idx_assigned_proto_k_list = []
        n_assigned_proto_k = []
        # Computing average intra cluster distance (Cluster diameter)
        d_avg_intra_k = np.zeros([n_protos])
        for k in range(n_protos):
            # The k'th proto
            pantype_k = pantypes[k]

            # Finding the observations assigned to proto k
            idx_assigned_proto_k = np.where(np.array(labels) == k)[0]
            idx_assigned_proto_k_list.append(idx_assigned_proto_k)
            z_assigned_proto_k = z[idx_assigned_proto_k]
            n_assigned_proto_k.append(len(idx_assigned_proto_k))

            # Computing the icntra cluster distance (cluster diameter as average of intra cluster dist)
            d = torch.cdist(
                torch.tensor(z_assigned_proto_k), torch.tensor(pantype_k[None, :]), p=2
            )
            d_avg_intra_k[k] = torch.mean(d)

    # Computing the inter cluter distances
    d_inter_k = torch.cdist(torch.tensor(pantypes), torch.tensor(pantypes), p=2)

    # Setting self distance to zero, which does not always happen in cdist due to imprecision
    for k in range(n_protos):
        d_inter_k[k, k] = 0

    # Computing the DB cluster similarity measure
    R_ij = np.zeros([n_protos, n_protos])

    for i in range(n_protos):
        for j in range(n_protos):
            if i == j:
                R_ij[i, j] = 0
            else:
                R_ij[i, j] = (d_avg_intra_k[i] + d_avg_intra_k[j]) / d_inter_k[
                    i, j
                ]  # (s_i + s_j / d_ij)

    # Creating a list of the max cluster similarity scores for each cluster
    R_ij_max = []
    for k in range(n_protos):
        R_ij_max.append(np.max(R_ij[k, :]))

    # Computing the DB score as the mean
    DB_score = np.mean(R_ij_max)

    # print(f"\nRemaining pantypes: {n_protos}")

    # print(f"\nDB score: {np.round(DB_score,5)}")

    return DB_score, ood_protos_idx
