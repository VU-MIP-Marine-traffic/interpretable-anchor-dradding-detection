"""Plotting helpers for inference, reconstruction analysis, and geospatial visuals."""

import os
import warnings
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import contextily as ctx
import geopandas as gpd
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pandas
import pandas as pd
import pytz
import torch
import umap.umap_ as umap
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgba
from matplotlib.legend_handler import HandlerBase, HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.axes_grid1 import make_axes_locatable
from shapely.geometry import LineString
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm import tqdm

from model_utils.config import ModelConfigLoader
from SEAuAIS.SEAuAIS_model import define_model

warnings.filterwarnings("ignore", "GeoSeries.notna", UserWarning)


# ============================================================================
# MAIN PLOTTING FUNCTIONS - Used in Active Inference
# ============================================================================
# These functions are actively used in the main inference notebooks and scripts:
# - plot_recon_dist
# - plot_recon_dist_with_threshold
# - plot_ship_inference
# - plot_ship_inference_advanced (renamed from plot_ship_inference2)
# - plot_ship_inference_with_anomaly
# - plot_single_ship_route_from_detected
# - plot_ship_route_from_detected
# - plot_ship_routes_as_dotes
# - plot_cables
# - plot_model_umap
# - plot_multi_model_selected_pantypes_vs_baseline
#
# Modifications to these functions may affect production code.
# Custom tuple subclasses for legend handles
class MarkerTuple(tuple):
    pass


class ArrowTuple(tuple):
    pass


# Custom handler for a tuple of arrow patches
class HandlerArrowTuple(HandlerBase):
    def create_artists(
        self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
    ):
        n = len(orig_handle)
        artists = []
        for i, arrow in enumerate(orig_handle):
            sub_width = width / n
            x0 = xdescent + i * sub_width + 0.1 * sub_width
            x1 = xdescent + i * sub_width + 0.9 * sub_width
            center_y = ydescent + height / 2.0
            arrow_style = getattr(arrow, "my_arrowstyle", "Simple")
            fc = to_rgba(arrow.get_facecolor() or "none")
            ec = to_rgba(arrow.get_edgecolor() or "black")
            arrow_artist = FancyArrowPatch(
                (x0, center_y),
                (x1, center_y),
                arrowstyle=arrow_style,
                mutation_scale=fontsize,
                facecolor=fc,
                edgecolor=ec,
                lw=arrow.get_linewidth(),
            )
            arrow_artist.set_transform(trans)
            artists.append(arrow_artist)
        return artists


# Handler for individual FancyArrowPatch objects
class HandlerArrow(HandlerBase):
    def create_artists(
        self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
    ):
        center_y = ydescent + height / 2.0
        x0 = xdescent + 0.1 * width
        x1 = xdescent + 0.9 * width
        arrow_style = getattr(orig_handle, "my_arrowstyle", "Simple")
        fc = to_rgba(orig_handle.get_facecolor() or "none")
        ec = to_rgba(orig_handle.get_edgecolor() or "black")
        arrow = FancyArrowPatch(
            (x0, center_y),
            (x1, center_y),
            arrowstyle=arrow_style,
            mutation_scale=fontsize,
            facecolor=fc,
            edgecolor=ec,
            lw=orig_handle.get_linewidth(),
        )
        arrow.set_transform(trans)
        return [arrow]


def plot_recon_dist(
    X_data: torch.Tensor,
    y: torch.Tensor,
    y_mmsi: np.ndarray,
    X_ref: torch.Tensor,
    y_ref: torch.Tensor,
    y_mmsi_ref: np.ndarray,
    model: torch.nn.Module,
    timeframe: List[float],
    df_ships: pd.DataFrame,
    top_amount: int = 5,
    top_points: int = 18,
    ships_of_interest: Dict[int, Dict[str, str]] | None = None,
    save_path: Optional[str] = None,
    fig_name: Optional[str] = None,
    pred_len: int = 0,
    plot_all_top_markers: bool = True,
    threshold: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """
    Plot the reconstruction distribution of ships based on their reconstruction errors.

    Parameters:
        X_data (torch.tensor): Input data tensor.
        y (torch.tensor): Target data tensor.
        y_mmsi (np.array): Array of MMSI numbers.
        X_ref (torch.tensor): Reference input data tensor.
        y_ref (torch.tensor): Reference target data tensor.
        y_mmsi_ref (np.array): Array of MMSI numbers for reference data.
        model (torch.nn.Module): Neural network model.
        timeframe (list): List containing the timeframe for the data.
        df_ships (pd.DataFrame): DataFrame containing ship information.
        top_amount (int, optional): Number of top reconstructed ships to display. Up to 5 is supported for individual markers.
        top_points (int, optional): Number of top points to consider for reconstruction loss. Defaults to 18.
        ships_of_interest (dict): Dictionary of with MMSI and corresponding style.
        save_path (str, optional): Path to save the plot. Defaults to None.
        fig_name (str, optional): Name of the figure file. Defaults to None.
        pred_len (int, optional): Length of the prediction sequence. Defaults to 0.
        plot_all_top_markers (bool, optional): Whether to plot all markers for the vessels in top markers. Defaults to True.
        threshold (float, optional): Threshold for reconstruction loss to plot a vertical dashed line. Defaults to None.

    Returns:
        dict: Dictionary containing MMSI numbers of top reconstructed ships.
    """

    ships_of_interest = ships_of_interest or {}

    slice = (
        -pred_len if pred_len != 0 else None
    )  # If a prediction length is set, use this length as slice from X (as prediction) rest is seen as hisrotic data
    _, decoded, pred_seq, _, _, _, _, _, _ = model(
        X_data[:, :slice, :], y, is_train=False, is_elim=False
    )  # Get reconstructed sequence from the model

    rec_loss = (
        X_data[:, :slice, :].numpy() - decoded.cpu().detach().numpy()
    ) ** 2  # Calculate the reconstruction loss
    rec_loss[X_data[:, :slice, :] == 0] = (
        0  # Set the reconstruction loss to 0 where the input data is 0
    )

    if top_points:
        # Compute combined reconstruction loss for all features at each time point
        combined_rec_loss = np.sum(rec_loss, axis=2)  # Shape: (num_sequences, time_points)
        if pred_seq is not None:  # If a prediction is specified
            pred_loss = (X_data[:, slice:, :].numpy() - pred_seq.cpu().detach().numpy()) ** 2
            combined_pred_loss = np.mean(
                np.sum(pred_loss, axis=2), axis=1
            )  # Shape: (num_sequences, time_points)
        else:
            combined_pred_loss = 0

        # Compute mean of highest N non-zero values (or all non-zero values if fewer than N exist)
        total_rec_loss = np.zeros(combined_rec_loss.shape[0])
        for i in range(combined_rec_loss.shape[0]):
            # Get all non-zero values for this sequence
            nonzero_values = combined_rec_loss[i][combined_rec_loss[i] != 0]
            # If there are non-zero values:
            if len(nonzero_values) > 0:
                # Use either all available non-zero values or top_points, whichever is smaller
                use_points = min(top_points, len(nonzero_values))
                # Sort and take the highest values
                sorted_values = np.sort(nonzero_values)[-use_points:]
                # Calculate the mean
                total_rec_loss[i] = np.mean(sorted_values)

        # Combine with loss for prediction
        total_rec_loss = total_rec_loss + combined_pred_loss
    else:
        # Compute normal MSE
        summed_across_features = np.sum(rec_loss, axis=2)
        masked_rec_loss = np.ma.masked_equal(summed_across_features, 0)
        total_rec_loss = np.ma.mean(masked_rec_loss, axis=1).filled(0)

    # Set markers and styles for top 5
    marker_styles = ["p", "s", "*", "h", "D"]  # Pentagon  # Square  # Star  # Hexagon  # Diamond
    colors = ["darkmagenta", "darkgreen", "slategray", "darkred", "steelblue"]

    s = 200  # marker size
    lwidth = 0.75

    plt.figure(figsize=(16, 8))

    # Determine the number of bins dynamically using Sturges' formula or Freedman-Diaconis rule
    n = len(total_rec_loss)

    # Option 1: Sturges' formula
    sturges_bins = int(np.ceil(np.log2(n) + 1))

    # Option 2: Freedman-Diaconis rule
    iqr = np.subtract(*np.percentile(total_rec_loss, [75, 25]))
    bin_width = 2 * iqr / np.cbrt(n)
    freedman_bins = int(np.ceil((np.max(total_rec_loss) - np.min(total_rec_loss)) / bin_width))

    # Choose the number of bins based on the method you prefer
    num_bins = max(1, max(sturges_bins * 3, freedman_bins * 3))

    # Calculate weights for histogram
    weights = np.ones_like(total_rec_loss) / len(total_rec_loss)

    # Plot histogram with weights
    hist_values, bin_edges, _ = plt.hist(
        total_rec_loss,
        bins=num_bins,
        color="cornflowerblue",
        weights=weights,
        alpha=0.9,
        label=f"Histogram of {len(total_rec_loss)} route observations",
        zorder=0,
        edgecolor="black",
    )

    if threshold is not None:
        plt.axvline(
            x=threshold,
            color="black",
            linestyle="--",
            linewidth=4,
            label=f"Threshold = {threshold:.2f}",
        )

    # Calculate bin centers for interpolation
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    ships_of_interest_counter = 0
    placement = 0

    sort_recon = np.sort(total_rec_loss)[::-1]
    sort_indices = np.argsort(total_rec_loss)[::-1]
    top_indices = np.argsort(total_rec_loss)[-top_amount:][::-1]
    sort_mmsi = y_mmsi[sort_indices]
    mmsi_top = y_mmsi[top_indices]

    top_recon_dict = {}

    # Add jitter to the y-coordinate of the markers to avoid overlap
    temp_prev_x, temp_prev_y = 0, 0
    tol_threshold_marker = max(total_rec_loss) * 0.01
    min_marker_y = max(hist_values) * 0.02

    print(f"Top {top_amount} worst ronstructed ships are:")
    for i, (ID, mmsi) in enumerate(zip(top_indices, mmsi_top)):
        if mmsi in ships_of_interest.keys():
            color = ships_of_interest[mmsi]["color"]
            marker = ships_of_interest[mmsi]["marker"]
        else:
            color = colors[ships_of_interest_counter]
            marker = marker_styles[ships_of_interest_counter]
            ships_of_interest_counter += 1

        x = total_rec_loss[ID]  # X-coordinate of the vertical line

        name = df_ships["Ship Name"][df_ships["mmsi"] == mmsi].values[0]

        print(f"Name: {name} with mmsi: {mmsi}. Reconstruction error: {x:.3}")

        # Calculate jitter
        marker_y = max(min_marker_y, (np.interp(x, bin_centers, hist_values) * 1.2))
        jitter = (
            max(hist_values) * -0.005
            if temp_prev_y > marker_y and marker_y > max(hist_values) * 0.01
            else max(hist_values) * 0.02
        )
        marker_y = marker_y + jitter if abs(temp_prev_x - x) < tol_threshold_marker else marker_y
        temp_prev_x, temp_prev_y = x, marker_y

        # plot verticle line with marker for vessel
        plt.plot([x, x], [0, marker_y], linestyle="--", color="black", linewidth=lwidth, zorder=1)
        plt.scatter(
            x, marker_y, c=color, marker=marker, s=s, label=f"{i+1}: {name} ({x:.3})", zorder=2
        )

        top_indices_mmsi = np.argsort(total_rec_loss)[::-1][
            np.where(y_mmsi[np.argsort(total_rec_loss)[::-1]] == mmsi)[0]
        ]
        if mmsi in top_recon_dict.keys():
            top_recon_dict[mmsi] += x
        else:
            top_recon_dict[mmsi] = x
            if plot_all_top_markers:
                for ID_sub in top_indices_mmsi:
                    if ID_sub not in top_indices:
                        mmsi_sub = y_mmsi[ID_sub]
                        x = total_rec_loss[ID_sub]  # X-coordinate of the vertical line

                        name = df_ships["Ship Name"][df_ships["mmsi"] == mmsi_sub].values[0]

                        top_recon_dict[mmsi_sub] += x

                        # Compute the y-value using the KDE function at the marker_x position
                        marker_y = np.interp(x, bin_centers, hist_values) * 1.2
                        plt.plot(
                            [x, x],
                            [0, marker_y],
                            linestyle="--",
                            color="black",
                            linewidth=lwidth,
                            zorder=1,
                        )
                        plt.scatter(x, marker_y, c=color, marker=marker, s=s, zorder=2)

    # Plot all routes of vessels in top n
    if plot_all_top_markers:
        for ship, style_dict in ships_of_interest.items():
            name = df_ships["Ship Name"][df_ships["mmsi"] == mmsi_sub].values[0]

            IDs = np.where(y_mmsi == ship)[0]

            worst_recon = np.where(np.isin(sort_indices, IDs))[0]

            if len(np.where(y_mmsi == ship)[0]) != 0 and ship not in mmsi_top:
                for ID in IDs:
                    color = style_dict["color"]
                    marker = style_dict["marker"]

                    # Create a custom vertical dashed line
                    x = total_rec_loss[ID]  # X-coordinate of the vertical line

                    placement = np.where(sort_indices == ID)[0][0]
                    if placement == worst_recon[0]:
                        # Compute the y-value using the KDE function at the marker_x position
                        marker_y = np.interp(x, bin_centers, hist_values) * 1.2
                        plt.plot(
                            [x, x],
                            [0, marker_y],
                            linestyle="--",
                            color="black",
                            linewidth=lwidth,
                            zorder=1,
                        )
                        plt.scatter(
                            x,
                            marker_y,
                            c=color,
                            marker=marker,
                            s=s,
                            label=f"{placement+1}: {name}",
                            zorder=2,
                        )
                    else:
                        # Compute the y-value using the KDE function at the marker_x position
                        marker_y = np.interp(x, bin_centers, hist_values) * 1.2
                        plt.plot(
                            [x, x],
                            [0, marker_y],
                            linestyle="--",
                            color="black",
                            linewidth=lwidth,
                            zorder=1,
                        )
                        plt.scatter(x, marker_y, c=color, marker=marker, s=s, zorder=2)

    # Plot reference distribution of train data
    if X_ref is not None:
        _, decoded_ref, _, _, _, _, _, _ = model(X_ref, y_ref, is_train=False, is_elim=False)

        rec_loss_ref = (X_ref.numpy() - decoded_ref.cpu().detach().numpy()) ** 2
        rec_loss_ref[X_ref == 0] = 0

        total_rec_loss_ref = np.sum(np.mean(rec_loss_ref, axis=1), axis=1)

        unique_numbers_ref = np.unique(y_mmsi_ref)

        recon_mmsi_ref = [
            np.mean(total_rec_loss_ref[y_mmsi_ref == mmsi]) for mmsi in unique_numbers_ref
        ]

        n_ref = len(recon_mmsi_ref)
        # Option 1: Sturges' formula
        sturges_bins_ref = int(np.ceil(np.log2(n_ref) + 1))

        # Option 2: Freedman-Diaconis rule
        iqr = np.subtract(*np.percentile(recon_mmsi_ref, [75, 25]))
        bin_width = 2 * iqr / np.cbrt(n_ref)
        freedman_bins_ref = int(
            np.ceil((np.max(recon_mmsi_ref) - np.min(recon_mmsi_ref)) / bin_width)
        )

        # Choose the number of bins based on the method you prefer (use min to prevent too many bins)
        num_bins_ref = max(1, min(sturges_bins_ref, freedman_bins_ref))

        plt.hist(
            recon_mmsi_ref,
            bins=num_bins_ref,
            color="gray",
            density=True,
            edgecolor="black",
            alpha=0.5,
            label="Reference Distribution",
        )

        top_indices_ref = np.argsort(recon_mmsi_ref)[-top_amount:][::-1]

        mmsi_top_ref = unique_numbers_ref[top_indices_ref]

        print(f"Top {top_amount} worst ronstructed ships in train are:")
        for i, (ID, mmsi) in enumerate(zip(top_indices_ref, mmsi_top_ref)):
            x = recon_mmsi_ref[ID]  # X-coordinate of the vertical line

            name = df_ships["Ship Name"][df_ships["mmsi"] == mmsi].values[0]

            print(f"Name: {name} with mmsi: {mmsi}. Reconstruction error: {x:.3}")

    x_percent = (
        round(top_points / X_data.shape[1] * 100) if top_points else 100
    )  # Calculate the percentage of the top points (for legend and label)

    plt.xlabel(f"Reconstruction Loss (MSE$_{{{x_percent}\\%}}$)", fontsize=20)
    plt.ylabel("Proportion of obs. in bin", fontsize=20)
    plt.title(
        f"Timeframe: {timeframe[0].split('T')[0]} - {timeframe[1].split('T')[0]}", fontsize=20
    )
    plt.yticks(fontsize=20)
    plt.xticks(fontsize=20)
    plt.legend(
        title=f"Ranked by reconstruction loss (MSE$_{{{x_percent}\\%}}$)",
        fontsize=20,
        title_fontsize=20,
    )

    if save_path is not None:
        plt.savefig(os.path.join(save_path, f"{fig_name}.jpg"), bbox_inches="tight", dpi=800)
        plt.savefig(os.path.join(save_path, f"{fig_name}.pdf"), bbox_inches="tight")

    plt.show()

    return top_recon_dict, (sort_indices, sort_recon, sort_mmsi)


def plot_recon_dist_with_threshold(
    X_data: torch.Tensor,
    y: torch.Tensor,
    y_mmsi: np.ndarray,
    X_ref: torch.Tensor,
    y_ref: torch.Tensor,
    y_mmsi_ref: np.ndarray,
    model: torch.nn.Module,
    timeframe: List[float],
    df_ships: pd.DataFrame,
    threshold: float,
    y_anomaly: np.ndarray,
    top_points: int = 25,
    ships_of_interest: Dict[int, Dict[str, str]] | None = None,
    save_path: Optional[str] = None,
    fig_name: Optional[str] = None,
    pred_len: int = 0,
    plot_config: Dict[str, bool] | None = None,
) -> Dict[str, List[int]]:
    """
    Plot the reconstruction distribution of ship routes based on reconstruction errors
    and identify anomalies using a specified threshold.

    Parameters:
        X_data (torch.tensor): Input data tensor for the model.
        y (torch.tensor): Target data tensor.
        y_mmsi (np.array): Array of MMSI numbers for the input data.
        X_ref (torch.tensor): Reference input data tensor for comparison.
        y_ref (torch.tensor): Reference target data tensor.
        y_mmsi_ref (np.array): Array of MMSI numbers for the reference data.
        model (torch.nn.Module): Neural network model for reconstruction.
        timeframe (list): Timeframe for the data being analyzed.
        df_ships (pd.DataFrame): DataFrame containing ship information.
        threshold (float): Threshold value for anomaly detection.
        y_anomaly (np.array): Array indicating true anomaly labels.
        top_points (int, optional): Number of top reconstructed points to consider. Defaults to 25.
        ships_of_interest (dict, optional): Dictionary of MMSI numbers of ships of interest. Defaults to {}.
        save_path (str, optional): Path to save the plot. Defaults to None.
        fig_name (str, optional): Name of the figure file to save. Defaults to None.
        pred_len (int, optional): Length of prediction sequence. Defaults to 0.
        plot_config (dict, optional): Configuration for plot elements. Defaults to {"legend": True, "markers": True, "metric_box": True}.

    Returns:
        dict: Contains ship routes classified as anomalies, false negatives, and true positives.
    """
    if plot_config is None:
        plot_config = {"legend": True, "markers": True, "metric_box": True}

    slice = (
        -pred_len if pred_len != 0 else None
    )  # If a prediction length is set, use this length as slice from X (as prediction) rest is seen as hisrotic data
    _, decoded, pred_seq, _, _, _, _, _, _ = model(
        X_data[:, :slice, :], y, is_train=False, is_elim=False
    )  # Get reconstructed sequence from the model

    # Use .clone().detach() to prevent corruption of shared memory
    X_slice = X_data[:, :slice, :].clone().detach().numpy()
    rec_loss = (X_slice - decoded.cpu().detach().numpy()) ** 2  # Calculate the reconstruction loss
    rec_loss[X_slice == 0] = 0  # Set the reconstruction loss to 0 where the input data is 0

    # x_percent = round(top_points / X_data.shape[1] * 100)

    if top_points:
        # Compute combined reconstruction loss for all features at each time point
        combined_rec_loss = np.sum(rec_loss, axis=2)  # Shape: (num_sequences, time_points)
        if pred_seq is not None:
            # Use .clone().detach() to prevent corruption
            X_pred_slice = X_data[:, slice:, :].clone().detach().numpy()
            pred_loss = (X_pred_slice - pred_seq.cpu().detach().numpy()) ** 2
            combined_pred_loss = np.mean(
                np.sum(pred_loss, axis=2), axis=1
            )  # Shape: (num_sequences, time_points)
        else:
            combined_pred_loss = 0
        # Compute mean of highest N non-zero values (or all non-zero values if fewer than N exist)
        total_rec_loss = np.zeros(combined_rec_loss.shape[0])
        for i in range(combined_rec_loss.shape[0]):
            # Get all non-zero values for this sequence
            nonzero_values = combined_rec_loss[i][combined_rec_loss[i] > 0]
            # If there are non-zero values:
            if len(nonzero_values) > 0:
                # Use either all available non-zero values or top_points, whichever is smaller
                use_points = min(top_points, len(nonzero_values))
                # Sort and take the highest values
                sorted_values = np.sort(nonzero_values)[-use_points:]
                # Calculate the mean
                total_rec_loss[i] = np.mean(sorted_values)

        # Combine with loss for prediction
        total_rec_loss = total_rec_loss + combined_pred_loss
    else:
        # Compute normal MSE
        summed_across_features = np.sum(rec_loss, axis=2)
        masked_rec_loss = np.ma.masked_equal(summed_across_features, 0)
        total_rec_loss = np.ma.mean(masked_rec_loss, axis=1).filled(0)

    s = 100  # marker size
    lwidth = 0.75

    plt.figure(figsize=(16, 8))

    # Determine the number of bins dynamically using Sturges' formula or Freedman-Diaconis rule
    n = len(total_rec_loss)

    # Option 1: Sturges' formula
    sturges_bins = int(np.ceil(np.log2(n) + 1))

    # Option 2: Freedman-Diaconis rule
    iqr = np.subtract(*np.percentile(total_rec_loss, [75, 25]))
    bin_width = 2 * iqr / np.cbrt(n)
    freedman_bins = int(np.ceil((np.max(total_rec_loss) - np.min(total_rec_loss)) / bin_width))

    # Choose the number of bins based on the method you prefer
    num_bins = max(1, max(sturges_bins * 3, freedman_bins * 3))

    # Plot histogram
    hist_values, bin_edges, _ = plt.hist(
        total_rec_loss,
        bins=num_bins,
        color="cornflowerblue",
        density=False,
        alpha=0.9,
        label=f"Histogram of {len(total_rec_loss)} route observations",
        zorder=0,
        edgecolor="black",
    )

    # Plot vertical dashed line for threshold
    plt.axvline(
        x=threshold,
        color="black",
        linestyle="--",
        linewidth=2,
        label=f"Threshold = {threshold:.2f}",
    )

    # Calculate bin centers for interpolation
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    sort_recon = np.sort(total_rec_loss)[::-1]
    sort_indices = np.argsort(total_rec_loss)[::-1]
    sort_mmsi = y_mmsi[sort_indices]

    true_labels = y_anomaly[sort_indices]

    top_recon_dict = {}

    # Calculate recall at optimal threshold
    predicted_labels = (sort_recon >= threshold).astype(int)
    print(true_labels[predicted_labels == 1].sum())
    recall = recall_score(true_labels, predicted_labels)
    precision = precision_score(true_labels, predicted_labels)
    # False positive rate: share of normal routes wrongly flagged as anomalies
    n_false_pos = int(((predicted_labels == 1) & (true_labels == 0)).sum())
    n_true_neg = int(((predicted_labels == 0) & (true_labels == 0)).sum())
    fpr = n_false_pos / (n_false_pos + n_true_neg) if (n_false_pos + n_true_neg) > 0 else 0.0
    print(
        f"FPR at optimal threshold ({threshold:.2f}): {fpr:.3f} "
        f"({n_false_pos} of {n_false_pos + n_true_neg} normal routes flagged)"
    )

    conf_colors = {
        (1, 1): "darkgreen",  # TP (green)
        (1, 0): "darkorange",  # FN (orange)
        (0, 1): "darkred",  # FP (red)
        (0, 0): "navy",  # TN (blue)
    }

    ships_of_interest_counter = 0

    top_recon_dict = {}
    mmsi_placement = {}
    legend_labels = {}
    ship_routes_pos = {}
    ship_routes_TP = {}

    predicted_labels_bool = np.array(predicted_labels, dtype=bool)

    for i, (recon, mmsi) in enumerate(
        zip(sort_recon[predicted_labels_bool], sort_mmsi[predicted_labels_bool])
    ):
        mmsi = int(mmsi)
        color = (
            conf_colors[(1, 1)] if predicted_labels[i] == true_labels[i] else conf_colors[(0, 1)]
        )
        marker = (
            ships_of_interest[mmsi]["marker"]
            if ships_of_interest is not None and mmsi in ships_of_interest
            else "s"
        )
        ships_of_interest_counter += 1 if marker == "s" else 0

        x = recon

        name = df_ships["Ship Name"][df_ships["mmsi"] == mmsi].values[0]
        temp_ship_route = {int(i + 1): X_data[sort_indices[i]]}

        if mmsi in mmsi_placement:
            if color in mmsi_placement[mmsi]:
                ship_routes_pos[mmsi].update(temp_ship_route)
                mmsi_placement[mmsi][color] += f", {i+1}"
            else:
                ship_routes_pos[mmsi].update(temp_ship_route)
                mmsi_placement[mmsi][color] = f"{i+1}"
        else:
            mmsi_placement[mmsi] = {}
            ship_routes_pos[mmsi] = temp_ship_route.copy()
            mmsi_placement[mmsi][color] = f"{i+1}"

        if predicted_labels[i] == true_labels[i]:
            if mmsi in ship_routes_TP:
                ship_routes_TP[mmsi].update(temp_ship_route)
            else:
                ship_routes_TP[mmsi] = temp_ship_route.copy()

        if plot_config["markers"]:  # Plot markers of detected vessels
            marker_y = np.interp(x, bin_centers, hist_values)
            plt.plot(
                [x, x], [0, marker_y], linestyle="--", color="black", linewidth=lwidth, zorder=1
            )
            plt.scatter(x, marker_y, c=color, marker=marker, s=s, zorder=2)

        if plot_config["legend"]:
            label_str = f"{mmsi_placement[mmsi][color]}: {name}"
            legend_labels[(mmsi, color)] = (marker, label_str)

        # Update top reconstruction dictionary
        top_recon_dict[mmsi] = top_recon_dict.get(mmsi, 0) + x

    print(f"Number of ships classified as anomalies: {len(mmsi_placement)}")
    # Create the legend with only the latest label for each mmsi
    if plot_config["legend"]:
        for (mmsi, color), (marker, label) in legend_labels.items():
            plt.scatter([], [], c=color, marker=marker, s=s, label=label)

    mmsi_placement = {}
    legend_labels = {}
    ship_routes_false_neg = {}
    if ships_of_interest is not None:
        for mmsi, style_dict in ships_of_interest.items():
            IDs = np.where((sort_mmsi == mmsi) & (sort_recon < threshold))[0]
            name = df_ships["Ship Name"][df_ships["mmsi"] == mmsi].values[0]

            for ID in IDs:
                temp_ship_route = {int(ID + 1): X_data[sort_indices[ID]]}
                # color = styles_ships_of_interest[ship]["color"]
                marker = style_dict["marker"]

                # Create a custom vertical dashed line
                x = sort_recon[ID]  # X-coordinate of the vertical line
                color = conf_colors[(true_labels[ID], int(x > threshold))]

                if mmsi in ship_routes_false_neg and color == "darkorange":
                    ship_routes_false_neg[mmsi].update(temp_ship_route)
                elif mmsi not in ship_routes_false_neg and color == "darkorange":
                    ship_routes_false_neg[mmsi] = temp_ship_route.copy()

                if mmsi in mmsi_placement:
                    if color in mmsi_placement[mmsi]:
                        mmsi_placement[mmsi][color] += f", {ID+1}"
                    else:
                        mmsi_placement[mmsi][color] = f"{ID+1}"
                else:
                    mmsi_placement[mmsi] = {}
                    mmsi_placement[mmsi][color] = f"{ID+1}"

                if plot_config["markers"]:
                    marker_y = np.interp(x, bin_centers, hist_values)
                    plt.plot(
                        [x, x],
                        [0, marker_y],
                        linestyle="--",
                        color="black",
                        linewidth=lwidth,
                        zorder=1,
                    )
                    # Only assign label if this is the last occurrence in the loop
                    label = f"{mmsi_placement[mmsi][color]}: {name}"
                    plt.scatter(x, marker_y, c=color, marker=marker, s=s, zorder=2)
                    # Store the latest label for each mmsi for use in the legend
                    legend_labels[mmsi] = (color, marker, label)

        sorted_data = sorted(
            mmsi_placement.items(),  # Sort items (ID, {line_color: label_str})
            key=lambda item: item[1][list(item[1].keys())[0]],  # Sort by label_str
        )
        if plot_config["markers"]:
            for mmsi, mmsi_dict in sorted_data:
                for color, label in mmsi_dict.items():
                    marker = ships_of_interest[mmsi]["marker"]
                    name = df_ships["Ship Name"][df_ships["mmsi"] == mmsi].values[0]
                    plt.scatter(
                        [],
                        [],
                        c=color,
                        marker=marker,
                        s=s,
                        label=f"{label}: {name}",
                    )

    # Plot reference distribution of train data
    if X_ref is not None:
        _, decoded_ref, _, _, _, _, _, _ = model(X_ref, y_ref, is_train=False, is_elim=False)

        rec_loss_ref = (X_ref.numpy() - decoded_ref.cpu().detach().numpy()) ** 2
        rec_loss_ref[X_ref == 0] = 0

        total_rec_loss_ref = np.sum(np.mean(rec_loss_ref, axis=1), axis=1)

        unique_numbers_ref = np.unique(y_mmsi_ref)

        recon_mmsi_ref = [
            np.mean(total_rec_loss_ref[y_mmsi_ref == mmsi]) for mmsi in unique_numbers_ref
        ]

        n_ref = len(recon_mmsi_ref)
        # Option 1: Sturges' formula
        sturges_bins_ref = int(np.ceil(np.log2(n_ref) + 1))

        # Option 2: Freedman-Diaconis rule
        iqr = np.subtract(*np.percentile(recon_mmsi_ref, [75, 25]))
        bin_width = 2 * iqr / np.cbrt(n_ref)
        freedman_bins_ref = int(
            np.ceil((np.max(recon_mmsi_ref) - np.min(recon_mmsi_ref)) / bin_width)
        )

        # Choose the number of bins based on the method you prefer (use min to prevent too many bins)
        num_bins_ref = max(1, min(sturges_bins_ref, freedman_bins_ref))

        plt.hist(
            recon_mmsi_ref,
            bins=num_bins_ref,
            color="gray",
            density=True,
            edgecolor="black",
            alpha=0.5,
            label="Reference Distribution",
        )

    conf_matrix = confusion_matrix(true_labels, predicted_labels)
    ConfusionMatrixDisplay(conf_matrix)
    tn, fp, fn, tp = conf_matrix.ravel()  # Extract values from confusion matrix

    ylim = plt.ylim()
    xlim = plt.xlim()

    # Dynamically position the confusion matrix values
    x_pos = (
        threshold + (xlim[1] - xlim[0]) * 0.02
    )  # Offset slightly to the right of the threshold line
    y_pos = ylim[1] * 0.85  # Position near the top of the histogram

    # Dynamically set the rectangle size based on the axis limits
    square_width = (xlim[1] - xlim[0]) * 0.12
    square_height = (ylim[1] - ylim[0]) * 0.15

    # Create a rectangle behind the text for the confusion matrix
    rectangle = patches.FancyBboxPatch(
        (
            (x_pos - square_width / 2) * 1.15,
            y_pos - square_height / 2,
        ),  # Center the rectangle on x_pos, y_pos
        square_width,
        square_height,
        boxstyle="round,pad=0.05",
        linewidth=1,
        edgecolor="black",
        facecolor="white",
        zorder=1,
    )

    # Annotate the confusion matrix in a 2x2 layout
    # Add dynamic text positions relative to the rectangle
    # Likely needs to be adjusted
    if plot_config["metric_box"]:
        # Add the rectangle to the plot
        plt.gca().add_patch(rectangle)
        text_spacing = square_height * 0.25
        plt.text(
            x_pos * 1.125 - square_width * 0.25,
            y_pos + text_spacing,
            f"TN: {tn}",
            fontsize=12,
            color="navy",
            ha="center",
        )
        plt.text(
            x_pos * 1.125 + square_width * 0.25,
            y_pos + text_spacing,
            f"FP: {fp}",
            fontsize=12,
            color="darkred",
            ha="center",
        )
        plt.text(
            x_pos * 1.125 - square_width * 0.25,
            y_pos - text_spacing,
            f"FN: {fn}",
            fontsize=12,
            color="darkorange",
            ha="center",
        )
        plt.text(
            x_pos * 1.125 + square_width * 0.25,
            y_pos - text_spacing,
            f"TP: {tp}",
            fontsize=12,
            color="darkgreen",
            ha="center",
        )
        plt.text(
            x_pos * 1.125,
            y_pos + text_spacing * 1.26 * 2.5,
            f"Recall: {recall:.2f}",
            fontsize=12,
            color="black",
            ha="center",
        )
        plt.text(
            x_pos * 1.125,
            y_pos + text_spacing * 2.5,
            f"Precision: {precision:.2f}",
            fontsize=12,
            color="black",
            ha="center",
        )

    if plot_config["legend"]:
        plt.legend(title="Ranked by reconstruction loss", fontsize=14, title_fontsize=14)
    exstra_str = f"by Top {top_points} Points pr. Route" if top_points else "by Route"
    plt.xlabel(f"Reconstruction Loss {exstra_str}", fontsize=14)
    plt.ylabel("Number of obs. in bin", fontsize=14)
    plt.title(f"Timeframe: {timeframe[0].split('T')[0]} - {timeframe[1].split('T')[0]}")

    if save_path is not None:
        plt.savefig(os.path.join(save_path, f"{fig_name}.jpg"), bbox_inches="tight")
        plt.savefig(os.path.join(save_path, f"{fig_name}.pdf"), bbox_inches="tight")

    plt.show()

    return ship_routes_pos, ship_routes_false_neg, ship_routes_TP


def plot_ship_inference(
    ax: plt.Axes,
    selected_pantypes: List[int],
    pantype_decoded: np.ndarray,
    prox_proto: np.ndarray,
    X_test: torch.Tensor | np.ndarray,
    x_std: np.ndarray,
    x_mean: np.ndarray,
    arrow_scale: float,
    fig_save_path: Optional[str] = None,
    cmap: plt.cm = plt.cm.jet,
    marker_step: int = 15,
    linewidths: float = 1.3,
    marker_size: int = 75,
    alpha: float = 1,
    arrow_step: int = 45,
    arrow_mut_scale: int = 20,
    norm_range: Tuple[int, int] = (0, 10),
) -> None:
    """
    Plot ship inference based on selected pantypes and trajectories.

    Parameters:
      selected_pantypes (list): Two pantype indices.
      pantype_decoded (np.ndarray): Array shaped (n_proto, seq_len, features)
                                      where features include [lat, lon, sog, cog].
      prox_proto (np.ndarray): A matrix used to select the closest trajectories.
      X_test (np.ndarray or torch.Tensor): Test trajectory data.
      x_std (np.ndarray): Standard deviation for scaling X_test.
      x_mean (np.ndarray): Mean for scaling X_test.
      minx, maxx, miny, maxy (float): Coordinate boundaries for the plot.
      fig_save_path (str): Directory to save the output figure.
      cmap: Colormap to use (defaults to plt.cm.jet).
      marker_step, linewidths, marker_size, alpha, arrow_step: Plotting parameters.
      arrow_mut_scale (int): Mutation scale used for arrows.
      norm_range (tuple): (vmin, vmax) to normalize the colormap.
    """
    global_norm = plt.Normalize(vmin=norm_range[0], vmax=norm_range[1])

    # Define pantype styles based on selected indices
    if len(selected_pantypes) == 1:
        pantype_styles = {
            selected_pantypes[0]: {
                "marker": "o",
                "color": "cornflowerblue",
                "arrow_style": "Fancy",
                "legend_arrow_style": "Fancy,head_length=0.3,head_width=0.3,tail_width=0.3",
                "name": f"Most similar pantype to M-5 ({selected_pantypes[0]+1})",
            }
        }
    else:
        pantype_styles = {
            selected_pantypes[0]: {
                "marker": "o",
                "color": "cornflowerblue",
                "arrow_style": "Fancy",
                "legend_arrow_style": "Fancy,head_length=0.3,head_width=0.3,tail_width=0.3",
                "name": f"Pantype {selected_pantypes[0]+1}",
            },
            selected_pantypes[1]: {
                "marker": "v",
                "color": "honeydew",
                "arrow_style": "Simple",
                "legend_arrow_style": "Simple,head_length=0.3, head_width=0.4, tail_width=0.2",
                "name": f"Pantype {selected_pantypes[1]+1}",
            },
        }

    # arrow_scale = (maxx - minx) / 50

    arrow_legend_handles = []
    arrow_labels = []

    for pantype_idx in selected_pantypes:
        style = pantype_styles[pantype_idx]
        # Get indices of closest trajectories for the current pantype
        closest_indices = np.where(prox_proto[:, pantype_idx] == 1)[0]

        if len(closest_indices) > 0:
            # --- Prototype processing ---
            proto_lat = pantype_decoded[pantype_idx, :, 0]
            proto_lon = pantype_decoded[pantype_idx, :, 1]
            proto_gdf = gpd.GeoDataFrame(
                geometry=gpd.points_from_xy(proto_lon, proto_lat), crs="EPSG:4326"
            ).to_crs(epsg=3857)
            proto_line = LineString([pt.coords[0] for pt in proto_gdf.geometry])
            proto_coords = np.array(proto_line.coords)
            proto_segments = [proto_coords[j : j + 2] for j in range(len(proto_coords) - 1)]
            proto_sog = pantype_decoded[pantype_idx, :, 2]
            proto_color_vals = (proto_sog[:-1] + proto_sog[1:]) / 2

            # --- Closest trajectories processing ---
            if hasattr(X_test, "clone"):
                X_plot = X_test.clone().numpy()
            else:
                X_plot = np.array(X_test)
            mask = (X_plot[:, :, 0] == 0) & (X_plot[:, :, 1] == 0)
            X_plot[mask] = np.nan
            X_plot = X_plot * x_std + x_mean

            traj_data = []
            for idx in closest_indices:
                traj = X_plot[idx, :, :]
                traj_sog = traj[:, 2]
                traj_cog = traj[:, 3]
                traj_lat = traj[:, 0]
                traj_lon = traj[:, 1]
                valid = ~np.isnan(traj_lat) & ~np.isnan(traj_lon)
                if np.sum(valid) < 2:
                    continue
                traj_gdf = gpd.GeoDataFrame(
                    geometry=gpd.points_from_xy(traj_lon[valid], traj_lat[valid]), crs="EPSG:4326"
                ).to_crs(epsg=3857)
                coords = np.array([pt.coords[0] for pt in traj_gdf.geometry])
                segments = [coords[k : k + 2] for k in range(len(coords) - 1)]
                traj_sog_valid = traj_sog[valid]
                color_vals = (traj_sog_valid[:-1] + traj_sog_valid[1:]) / 2
                traj_data.append(
                    (
                        segments,
                        color_vals,
                        np.array(traj_gdf.geometry.x.tolist()),
                        np.array(traj_gdf.geometry.y.tolist()),
                        traj_cog[valid],
                    )
                )

            # Recompute color values for the pantype segments
            proto_color_vals = (proto_sog[:-1] + proto_sog[1:]) / 2
            # pts_color_vals_proto = np.concatenate(([proto_color_vals[0]], proto_color_vals))

            proto_line = LineString([pt.coords[0] for pt in proto_gdf.geometry])
            proto_coords = np.array(proto_line.coords)
            proto_segments = [proto_coords[j : j + 2] for j in range(len(proto_coords) - 1)]

            proto_lc = LineCollection(
                proto_segments,
                linewidths=linewidths,
                cmap=cmap,
                norm=global_norm,
                linestyles="-",
                zorder=99,
                alpha=alpha,
            )
            proto_lc.set_array(proto_color_vals)
            ax.add_collection(proto_lc)

            ax.scatter(
                proto_gdf.geometry.x.values[::marker_step],
                proto_gdf.geometry.y.values[::marker_step],
                c=style["color"],
                alpha=alpha,
                s=marker_size,
                marker=style["marker"],
                label=style["name"],
                zorder=98,
            )

            # Plot pantype COG arrows
            proto_cog = np.deg2rad(pantype_decoded[pantype_idx, :-1, 3])
            proto_x = proto_gdf.geometry.x.values
            proto_y = proto_gdf.geometry.y.values
            for x0, y0, angle in zip(
                proto_x[::arrow_step], proto_y[::arrow_step], proto_cog[::arrow_step]
            ):
                dx = np.sin(angle) * arrow_scale
                dy = np.cos(angle) * arrow_scale
                arrow = FancyArrowPatch(
                    (x0, y0),
                    (x0 + dx, y0 + dy),
                    arrowstyle=style["arrow_style"],
                    mutation_scale=arrow_mut_scale,
                    color=style["color"],
                    lw=1,
                    zorder=100,
                )
                ax.add_patch(arrow)

            # Plot closest trajectories
            for j, (segments, color_vals, traj_x, traj_y, traj_cog) in enumerate(traj_data):
                label = "Closest Trajectory" if j == 0 else None
                traj_lc = LineCollection(
                    segments,
                    linewidths=linewidths,
                    cmap=cmap,
                    norm=global_norm,
                    linestyles="-",
                    zorder=51,
                    alpha=alpha,
                )
                traj_lc.set_array(color_vals)
                ax.add_collection(traj_lc)

                ax.scatter(
                    traj_x[::marker_step],
                    traj_y[::marker_step],
                    c=style["color"],
                    alpha=alpha,
                    s=marker_size,
                    marker=style["marker"],
                    edgecolors="k",
                    linewidths=0.5,
                    label=label,
                    zorder=50,
                )

                traj_c_rad = np.deg2rad(traj_cog)
                for x0, y0, angle in zip(
                    traj_x[::arrow_step], traj_y[::arrow_step], traj_c_rad[::arrow_step]
                ):
                    dx = np.sin(angle) * arrow_scale
                    dy = np.cos(angle) * arrow_scale
                    arrow = FancyArrowPatch(
                        (x0, y0),
                        (x0 + dx, y0 + dy),
                        arrowstyle=style["arrow_style"],
                        mutation_scale=arrow_mut_scale,
                        facecolor=style["color"],
                        edgecolor="k",
                        lw=1,
                        linewidth=1,
                        zorder=100,
                    )
                    ax.add_patch(arrow)

            # Create legend arrows
            legend_arrow_pantype = FancyArrowPatch(
                (0, 0),
                (0.25, 0),
                arrowstyle=style["legend_arrow_style"],
                mutation_scale=arrow_mut_scale,
                color=style["color"],
                lw=1,
            )
            legend_arrow_pantype.my_arrowstyle = style["legend_arrow_style"]

            legend_arrow_trajectory = FancyArrowPatch(
                (0, 0),
                (0.25, 0),
                arrowstyle=style["legend_arrow_style"],
                mutation_scale=arrow_mut_scale,
                facecolor=style["color"],
                edgecolor="k",
                lw=1,
            )
            legend_arrow_trajectory.my_arrowstyle = style["legend_arrow_style"]
            arrow_legend_handles.append(
                ArrowTuple((legend_arrow_pantype, legend_arrow_trajectory))
            )
            arrow_labels.append(f"COG for {style['name']} and its most sim. trajectory")

    # Create marker handles for legend
    marker_handles = []
    marker_labels = []
    for pantype_idx in selected_pantypes:
        style = pantype_styles[pantype_idx]
        pantype_handle = MarkerTuple(
            [
                Line2D(
                    [],
                    [],
                    marker=style["marker"],
                    color="none",
                    markerfacecolor=style["color"],
                    markeredgecolor="none",
                    markersize=10,
                ),
                Line2D(
                    [],
                    [],
                    marker=style["marker"],
                    color="none",
                    markerfacecolor=style["color"],
                    markeredgecolor="k",
                    markersize=10,
                ),
            ]
        )
        marker_handles.append(pantype_handle)
        marker_labels.append(f"{style['name']} and its most similar trajectory")

    combined_handles = marker_handles + arrow_legend_handles
    combined_labels = marker_labels + arrow_labels

    ax.legend(
        combined_handles,
        combined_labels,
        handler_map={
            MarkerTuple: HandlerTuple(ndivide=None),
            ArrowTuple: HandlerArrowTuple(),
            FancyArrowPatch: HandlerArrow(),
        },
        ncol=1,
        framealpha=0.75,
        facecolor="lightgrey",
        fontsize=20,
        title_fontsize=16,
        loc="upper left",
    )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=global_norm)
    sm.set_array([])
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("bottom", size="3%", pad=0.05)
    cbar = plt.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("Speed Over Ground (Knots)", fontsize=20)
    cbar.ax.tick_params(labelsize=20)


def plot_ship_inference_advanced(
    ax: plt.Axes,
    selected_pantypes: List[int],
    pantype_decoded: np.ndarray,
    category_mapping_back: Dict[int, str],
    arrow_scale: float,
    fig_save_path: Optional[str] = None,
    cmap: plt.cm = plt.cm.jet,
    marker_step: int = 15,
    linewidths: float = 1.3,
    marker_size: int = 75,
    alpha: float = 1,
    arrow_step: int = 45,
    arrow_mut_scale: int = 20,
    norm_range: Tuple[int, int] = (0, 10),
    loc: str = "upper right",
) -> None:
    """
    Plot ship inference based on selected pantypes only and add the class (category) of each pantype.

    Parameters:
      selected_pantypes (list): Prototype indices (one per class).
      pantype_decoded (np.ndarray): Array shaped (n_proto, seq_len, features)
                                      where features include [lat, lon, sog, cog].
      category_mapping_back (dict): Mapping from class index (0, 1, ...) to class label.
         Example: {0: 'Commercial', 1: 'Fishing', 2: 'Other', 3: 'Passenger', 4: 'Service'}
      arrow_scale (float): Scale factor for the arrow lengths.
      fig_save_path (str): Directory to save the output figure.
      cmap: Colormap for the line segments (defaults to plt.cm.jet).
      marker_step, linewidths, marker_size, alpha, arrow_step: Plotting parameters.
      arrow_mut_scale (int): Mutation scale used for arrows.
      norm_range (tuple): (vmin, vmax) to normalize the colormap.
    """
    from matplotlib.colors import ListedColormap

    n_proto = pantype_decoded.shape[0]
    n_classes = len(category_mapping_back)
    # Assume equal amount of pantypes per class.
    pantypes_per_class = n_proto // n_classes

    global_norm = plt.Normalize(vmin=norm_range[0], vmax=norm_range[1])
    # Use one color per class.
    map_col = ListedColormap(plt.cm.Set2.colors[1 : n_classes + 1])

    # Define a style for each pantype based on its global index.
    pantype_styles = {}
    markers = ["o", "v", "s", "^", "D"]  # Expand as needed.
    for proto in selected_pantypes:
        class_index = proto // pantypes_per_class
        category = category_mapping_back.get(class_index, "Unknown")
        pantype_styles[proto] = {
            "marker": markers[class_index],
            "color": map_col.colors[class_index],
            "arrow_style": "Fancy",
            "name": f"Pantype {proto+1} ({category})",
        }

    # Process each pantype (plot only pantypes)
    for pantype_idx in selected_pantypes:
        style = pantype_styles[pantype_idx]
        # Process pantype for plotting.
        proto_lat = pantype_decoded[pantype_idx, :, 0]
        proto_lon = pantype_decoded[pantype_idx, :, 1]
        proto_gdf = gpd.GeoDataFrame(
            geometry=gpd.points_from_xy(proto_lon, proto_lat), crs="EPSG:4326"
        ).to_crs(epsg=3857)
        proto_line = LineString([pt.coords[0] for pt in proto_gdf.geometry])
        proto_coords = np.array(proto_line.coords)
        proto_segments = [proto_coords[j : j + 2] for j in range(len(proto_coords) - 1)]
        proto_sog = pantype_decoded[pantype_idx, :, 2]
        proto_color_vals = (proto_sog[:-1] + proto_sog[1:]) / 2

        proto_lc = LineCollection(
            proto_segments,
            linewidths=linewidths,
            cmap=cmap,
            norm=global_norm,
            linestyles="-",
            zorder=99,
            alpha=alpha,
        )
        proto_lc.set_array(proto_color_vals)
        ax.add_collection(proto_lc)

        # Scatter without direct label; legend will be built later.
        ax.scatter(
            proto_gdf.geometry.x.values[::marker_step],
            proto_gdf.geometry.y.values[::marker_step],
            c=style["color"],
            edgecolors="k",  # Black outline for markers
            alpha=alpha,
            s=marker_size,
            marker=style["marker"],
            zorder=98,
        )

        # Plot pantype COG arrows with black outline.
        proto_cog = np.deg2rad(pantype_decoded[pantype_idx, :-1, 3])
        proto_x = proto_gdf.geometry.x.values
        proto_y = proto_gdf.geometry.y.values
        for x0, y0, angle in zip(
            proto_x[::arrow_step], proto_y[::arrow_step], proto_cog[::arrow_step]
        ):
            dx = np.sin(angle) * arrow_scale
            dy = np.cos(angle) * arrow_scale
            arrow = FancyArrowPatch(
                (x0, y0),
                (x0 + dx, y0 + dy),
                arrowstyle=style["arrow_style"],
                mutation_scale=arrow_mut_scale,
                facecolor=style["color"],
                edgecolor="k",  # Black outline for arrows
                lw=1,
                zorder=100,
            )
            ax.add_patch(arrow)

    # Create marker legend handles: one per pantype.
    marker_handles = []
    marker_labels = []
    for pantype_idx in selected_pantypes:
        style = pantype_styles[pantype_idx]
        handle = MarkerTuple(
            [
                Line2D(
                    [],
                    [],
                    marker=style["marker"],
                    linestyle="None",
                    markerfacecolor=style["color"],
                    markeredgecolor="k",
                    markersize=20,
                )
            ]
        )
        marker_handles.append(handle)
        marker_labels.append(f"{style['name']}")

    # Create a single arrow legend handle (drawn in neutral black) labeled "COG".
    legend_arrow_handle = FancyArrowPatch(
        (0, 0),
        (0.25, 0),
        arrowstyle="Fancy",
        mutation_scale=arrow_mut_scale,
        facecolor="k",
        edgecolor="k",
        lw=1,
    )
    combined_handles = marker_handles + [legend_arrow_handle]
    combined_labels = marker_labels + ["COG"]

    ax.legend(
        combined_handles,
        combined_labels,
        handler_map={MarkerTuple: HandlerTuple(ndivide=None), FancyArrowPatch: HandlerArrow()},
        ncol=1,
        framealpha=0.75,
        facecolor="lightgrey",
        fontsize=28,
        title_fontsize=28,
        loc=loc,
    )

    # sm = plt.cm.ScalarMappable(cmap=cmap, norm=global_norm)
    # sm.set_array([])
    # divider = make_axes_locatable(ax)
    # cax = divider.append_axes("bottom", size="3%", pad=0.05)
    # cbar = plt.colorbar(sm, cax=cax, orientation='horizontal')
    # cbar.set_label('Speed Over Ground (Knots)', fontsize=14)


def plot_ship_inference_with_anomaly(
    ax: plt.Axes,
    selected_pantypes: List[int],
    pantype_decoded: np.ndarray,
    prox_proto: np.ndarray,
    X_test: torch.Tensor | np.ndarray,
    x_std: np.ndarray,
    x_mean: np.ndarray,
    arrow_scale: float,
    anomaly_idx: Optional[int] = None,
    extra_pantypes: Optional[List[int]] = None,
    **kwargs: Dict,
) -> None:
    """
    Extended plot_ship_inference that overlays one anomaly trajectory in red.

    Parameters:
      anomaly_idx (int or None): index of the trajectory in X_test to highlight.
      extra_pantypes (list or None): alias for extra_pantypes (handles notebook typo).
      All other parameters are the same as plot_ship_inference, passed via kwargs.
    """
    # Handle the extra pantypes (use extra_pantypes if extra_pantypes is None)

    # 1) draw pantypes + closest trajectories
    plot_ship_inference(
        ax,
        selected_pantypes,
        pantype_decoded,
        prox_proto,
        X_test,
        x_std,
        x_mean,
        arrow_scale,
        **kwargs,
    )

    # 2) draw extra pantypes in grey if provided
    if extra_pantypes is not None and len(extra_pantypes) > 0:
        plot_greyed_pantypes(
            ax,
            pantype_decoded,
            extra_pantypes,
            marker_step=kwargs.get("marker_step", 15),
            marker_size=kwargs.get("marker_size", 75),
            linewidths=kwargs.get("linewidths", 1.3),
            alpha=0.5,
            zorder=90,
            arrow_step=30,
            arrow_scale=arrow_scale,
            arrow_mut_scale=kwargs.get("arrow_mut_scale", 20),
        )

    # 3) overlay anomaly
    if anomaly_idx is None:
        return

    # unstandardize and mask zero‐padded points
    X_arr = X_test.clone().numpy() if hasattr(X_test, "clone") else np.array(X_test)
    mask = (X_arr[:, :, 0] == 0) & (X_arr[:, :, 1] == 0)
    X_arr[mask] = np.nan
    X_arr = X_arr * x_std + x_mean

    traj = X_arr[anomaly_idx]
    lat, lon, sog, cog = traj[:, 0], traj[:, 1], traj[:, 2], traj[:, 3]
    valid = ~np.isnan(lat) & ~np.isnan(lon)
    if valid.sum() < 2:
        return

    # build GeoDataFrame and line segments
    gdf = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(lon[valid], lat[valid]), crs="EPSG:4326"
    ).to_crs(epsg=3857)
    coords = np.array([pt.coords[0] for pt in gdf.geometry])
    segments = [coords[i : i + 2] for i in range(len(coords) - 1)]
    color_vals = (sog[valid][:-1] + sog[valid][1:]) / 2

    # red dashed line for anomaly
    lc = LineCollection(
        segments,
        linewidths=kwargs.get("linewidths", 1.3),
        cmap=kwargs.get("cmap", plt.cm.jet),
        norm=plt.Normalize(*kwargs.get("norm_range", (0, 10))),
        linestyles="--",
        zorder=60,
    )
    lc.set_array(color_vals)
    ax.add_collection(lc)

    # red X markers
    ax.scatter(
        gdf.geometry.x.values[:: kwargs.get("marker_step", 15)],
        gdf.geometry.y.values[:: kwargs.get("marker_step", 15)],
        c="#D55E00",
        edgecolors="k",
        marker="X",
        s=kwargs.get("marker_size", 75),
        label="MELKART-5 anomaly trajectory",
        zorder=61,
    )

    # COG arrows in red
    angles = np.deg2rad(cog[valid])
    step = kwargs.get("arrow_step", 45)
    for x0, y0, ang in zip(
        gdf.geometry.x.values[::step], gdf.geometry.y.values[::step], angles[::step]
    ):
        dx = np.sin(ang) * arrow_scale
        dy = np.cos(ang) * arrow_scale
        arr = FancyArrowPatch(
            (x0, y0),
            (x0 + dx, y0 + dy),
            arrowstyle="Simple",
            mutation_scale=kwargs.get("arrow_mut_scale", 20),
            facecolor="#D55E00",
            edgecolor="k",
            lw=1,
            zorder=62,
        )
        ax.add_patch(arr)

    marker_handles, marker_labels = ax.get_legend_handles_labels()

    # Handle extra pantypes for legend
    if extra_pantypes is not None and len(extra_pantypes) > 0:
        grey_handle, grey_label = plot_greyed_pantypes(
            ax,
            pantype_decoded,
            extra_pantypes,
            marker_step=kwargs.get("marker_step", 15),
            marker_size=kwargs.get("marker_size", 75),
            linewidths=kwargs.get("linewidths", 1.3),
            alpha=0.5,
            zorder=90,
            arrow_step=30,
            arrow_scale=arrow_scale,
            arrow_mut_scale=kwargs.get("arrow_mut_scale", 20),
        )
        marker_handles.append(grey_handle)
        marker_labels.append(grey_label)

    # Create a single arrow legend handle (drawn in neutral black) labeled "COG".
    legend_arrow_handle = FancyArrowPatch(
        (0, 0),
        (0.25, 0),
        arrowstyle="Fancy",
        mutation_scale=kwargs.get("arrow_mut_scale", 20),
        facecolor="k",
        edgecolor="k",
        lw=1,
    )

    # Add arrow to legend
    marker_handles = marker_handles + [legend_arrow_handle]
    marker_labels = marker_labels + ["COG"]

    lg = ax.legend(
        marker_handles,
        marker_labels,
        handler_map={
            MarkerTuple: HandlerTuple(ndivide=None),
            ArrowTuple: HandlerArrowTuple(),
            FancyArrowPatch: HandlerArrow(),
        },
        ncol=1,
        framealpha=0.75,
        facecolor="lightgrey",
        fontsize=20,
        title_fontsize=16,
        loc="upper right",
    )
    frame = lg.get_frame()
    frame.set_zorder(20)
    for txt in lg.get_texts():
        txt.set_zorder(20)
    for handle in lg.legend_handles:
        try:
            handle.set_zorder(20)
        except Exception:
            pass


def plot_single_ship_route_from_detected(
    ax: plt.Axes,
    routes_dict: Dict[int, Dict],
    mmsi: int,
    df_ships: pd.DataFrame,
    threshold: float,
    unstandardize: List[float],
    loss: Optional[np.ndarray] = None,
    time: Optional[np.ndarray] = None,
    global_times: Optional[Tuple[float, float]] = None,
    global_loss: Optional[Tuple[float, float]] = None,
    top_n: Optional[int] = None,
    top_points: int = 18,
    show_legend: bool = True,
    heatmap: str = "spring_r",
    plot_title: bool = True,
) -> None:
    """
    Plot the route of a single ship based on detected reconstruction errors or time.

    This function visualizes the path of a ship using its reconstruction errors or time
    data, with options to customize the appearance and details of the plot.

    Parameters:
        ax: The matplotlib axis object to plot on.
        routes_dict (np.array): Dictionary containing ship routes data.
        mmsi (int): The MMSI number of the ship to plot.
        df_ships (pd.DataFrame): DataFrame containing ship information.
        threshold (float): Threshold value for reconstruction errors.
        unstandardize (list): List of values to unstandardize the data.
        loss (np.array, optional): Array of reconstruction errors. Defaults to None.
        time (np.array, optional): Array of time data. Defaults to None.
        global_times (Tuple[float, float], optional): Global time range for normalization. Defaults to None.
        global_loss (Tuple[float, float], optional): Global loss range for normalization. Defaults to None.
        top_n (int, optional): Number of top routes to display. Defaults to None.
        top_points (int, optional): Number of top points to consider for reconstruction loss. Defaults to 18.
        show_legend (bool, optional): Whether to display the legend. Defaults to True.
        heatmap (str, optional): Colormap for plotting. Defaults to "spring".
        plot_title (bool, optional): Whether to display the plot title. Defaults to True.

    Returns:
        None
    """

    # Extract ship information from the DataFrame
    instance = df_ships[df_ships["mmsi"] == mmsi]
    ship_name = instance["Ship Name"].values[0]
    ship_type = instance["General Type"].values[0]

    # Choose number of routes to plot (all is top_n is not specified)
    n_routes = top_n if top_n is not None else len(routes_dict[mmsi])

    min_l_w, max_l_w = 2, 5  # min and max width of trajectory lines

    if loss is not None:  # Calculate loss values if specified
        if global_loss is not None:
            start_loss_global, end_loss_global = global_loss[0], global_loss[1]
        else:
            start_loss_global, end_loss_global = np.min(loss[:top_n]), np.max(loss[:top_n])

        # normalize = mcolors.Normalize(vmin=start_loss_global, vmax=end_loss_global) # linear
        normalize = mcolors.PowerNorm(
            gamma=0.5, vmin=start_loss_global, vmax=end_loss_global
        )  # non-linear normalization
        cmap = cm.get_cmap(heatmap)
    elif time is not None or global_times is not None:  # Calculate time values if specified
        if global_times is not None:
            start_time_global, end_time_global = global_times[0], global_times[1]
        else:
            start_time_global, end_time_global = np.min(time[:top_n]), np.max(time[:top_n])
        normalize = mcolors.Normalize(vmin=start_time_global, vmax=end_time_global)
        cmap = cm.get_cmap("viridis")
    else:
        cmap = cm.get_cmap("inferno")  # You can choose a different colormap
        normalize = plt.Normalize(vmin=0, vmax=n_routes)

    # First, plot the explanatory legend
    if show_legend:
        ax.plot(
            [],
            [],
            label="# indicates rank by\nreconstruction error in window",
            linestyle="-",
            color="black",
        )  # Empty scatter for the explanation of legend

    # Plot the ship routes
    for i, (position, X_data) in enumerate(list(routes_dict[mmsi].items())[:top_n]):
        # Create a safe copy to prevent memory corruption
        X_data_safe = X_data.clone().detach()
        mask = (X_data_safe[:, 0] == 0) & (X_data_safe[:, 1] == 0)  # mask for zero-padded points
        X_data_safe[mask] = float("nan")
        X_data_numpy = X_data_safe.cpu().numpy() * unstandardize[1] + unstandardize[0]
        latitudes, longitudes = X_data_numpy[:, 0], X_data_numpy[:, 1]

        # Choose non zero-padded points for plotting
        valid_indices = [
            i
            for i, (lon, lat) in enumerate(zip(longitudes, latitudes))
            if not (np.isnan(lon) and np.isnan(lat))
        ]

        # Transform to EPSG:3857
        # Create a GeoDataFrame for the original data points
        gdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy(longitudes, latitudes), crs="EPSG:4326")

        # Reproject to EPSG:3857 for compatibility with basemap
        gdf = gdf.to_crs(epsg=3857)

        # Plot the original path
        # Filter non-empty points
        points = [gdf.geometry[i] for i in valid_indices if not gdf.geometry[i].is_empty]

        # Generate the coordinates as a list of tuples for each segment
        coords = [(point.x, point.y) for point in points]
        segments = [coords[i : i + 2] for i in range(len(coords) - 1)]

        # Assign a color to each segment based on the index
        if loss is not None:
            # Get the reconstruction error for this route and normalize it
            error = loss[i, valid_indices]
            # Assign a color to each segment based on the reconstruction error
            color = [cmap(normalize(e)) for e in error]  # Get colors for each valid point's error
            zorder = [normalize(e) for e in error]  # This will use the error value to set z-order
        elif time is not None:
            # Create time values for valid points
            start_time, end_time = time[i, 0], time[i, 1]
            time_values = np.linspace(start_time, end_time, len(valid_indices))
            color = [cmap(normalize(t)) for t in time_values]
            zorder = [normalize(t) for t in time_values]
        else:
            color = cmap(normalize(i))  # Assign a unique color for each set of coordinates

        # Set the line width based on the route index
        linewidth = min_l_w + (max_l_w - min_l_w) * (i + 1) / n_routes

        if loss is not None or time is not None:
            for j, (start, end) in enumerate(zip(coords[:-1], coords[1:])):
                # Map error to zorder: Higher errors/times get higher z-order (on top)
                zorder_inst = 1 + zorder[j]
                if j == 0 and show_legend:
                    ax.plot(
                        [start[0], end[0]],
                        [start[1], end[1]],
                        color=color[j],  # Use valid color format
                        linestyle="-",
                        linewidth=linewidth,
                        zorder=zorder_inst,
                        # label=f"{position}.",
                    )
                    # Sort the colors based on their intensity (sum of RGB values)
                    sorted_colors = sorted(color, key=lambda c: np.sum(c[:3]))

                    # Filter out white colors (assuming white is [1, 1, 1])
                    non_white_colors = [
                        c for c in sorted_colors if not np.allclose(c[:3], [1, 1, 1])
                    ]

                    # Take the top x non-white colors
                    top_x_colors = non_white_colors[:top_points]

                    # Compute the mean of these colors
                    mean_color = np.mean(top_x_colors, axis=0)
                    ax.plot(
                        [],
                        [],
                        color=mean_color,  # Use valid color format
                        linestyle="-",
                        linewidth=linewidth,
                        label=f"{position}.",
                    )
                else:
                    ax.plot(
                        [start[0], end[0]],
                        [start[1], end[1]],
                        color=color[j],  # Use valid color format
                        linestyle="-",
                        linewidth=linewidth,
                        zorder=zorder_inst,
                    )
        else:
            lc = LineCollection(
                segments,
                colors=color,
                linewidth=linewidth,
                label=f"{position}",
                zorder=n_routes - i + 1,
            )
            ax.add_collection(lc)

    # OBS: Set to false as this function is used for a dual plot
    if loss is not None and not show_legend and False:
        divider = make_axes_locatable(ax)  # Create a divider for the axes
        cax = divider.append_axes(
            "bottom", size="5%", pad=0.05
        )  # Create a new axes for the colorbar
        sm = plt.cm.ScalarMappable(
            cmap=cmap, norm=normalize
        )  # Create a ScalarMappable for the colorbar

        data_min, data_max = (
            loss[:top_n].min(),
            loss[:top_n].max(),
        )  # Get the min and max values for the colorbar

        cbar = plt.colorbar(sm, cax=cax, orientation="horizontal", fraction=0.1, pad=0.04)
        # tick_positions = np.linspace(data_min, data_max, num=5)
        cbar.set_label(
            # f"MSE$_{{7\\%}}$ per Route for {ship_name}", fontsize=15
            "Point-wise error",
            fontsize=20,
        )
        # low_label_pos = data_min + 0.05 * (data_max - data_min)  # 5% above min
        # high_label_pos = data_max - 0.05 * (data_max - data_min)  # 5% below max
        tick_values = np.linspace(start_loss_global, end_loss_global, num=5)
        cbar.set_ticks(tick_values)
        cbar.set_ticklabels([f"{val:.2f}" for val in tick_values], fontsize=20)
        cbar.set_ticks([data_min, data_max])
        cbar.set_ticklabels(["Low Error", "High Error"], fontsize=15)

    # OBS: Set to false as this function is used for a dual plot
    if time is not None and False:
        # Create a colorbar as a gradient legend
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=normalize)
        sm.set_array([])

        # Define tick positions for the colorbar based on the time values
        tick_positions = np.linspace(start_time_global, end_time_global, num=5)
        tick_labels = [
            datetime.fromtimestamp(ts).strftime("%y-%m-%d\n%H:%M") for ts in tick_positions
        ]

        cbar = plt.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.1, pad=0.04)
        cbar.set_label(f"Time {ship_name}", fontsize=15)
        cbar.set_ticks(tick_positions)  # Set ticks on the colorbar
        cbar.set_ticklabels(
            tick_labels, fontsize=15
        )  # Set the tick labels to formatted datetime strings
    if show_legend and plot_title:
        ax.set_title(
            f"The TP Ship routes for {ship_name} ({ship_type})\n$\\bf{{Numbered}}$ by worst overall reconstructions. Threshold: $\\mathbf{{{threshold:.2f}}}$",
            fontsize=35,
        )
    elif not show_legend and plot_title:
        ax.set_title(
            f"The true positive ship routes for {ship_name} ({ship_type}).",
            fontsize=35,
        )


def plot_ship_route_from_detected(
    ax: plt.Axes,
    routes_dict: Dict[int, Dict],
    df_ships: pd.DataFrame,
    unstandardize: List[float],
    loss: Optional[np.ndarray] = None,
    time: Optional[np.ndarray] = None,
    global_times: Optional[Tuple[float, float]] = None,
    top_n: Optional[int] = None,
    show_legend: bool = True,
    list_of_mmsis: Optional[List[int]] = None,
) -> None:
    """
    Plot the ship routes based on reconstruction errors or time data.

    This function visualizes ship routes on a given axis, using either reconstruction
    errors or time data to color the routes. It supports plotting multiple routes,
    highlighting specific ships, and saving the plot to a file.

    Parameters:
        ax (matplotlib.axes.Axes): The axis on which to plot the routes.
        routes_dict (np.array): Dictionary containing ship routes data.
        df_ships (pd.DataFrame): DataFrame with ship information.
        unstandardize (list): List of unstandardization parameters.
        loss (np.array, optional): Array of reconstruction errors. Defaults to None.
        time (np.array, optional): Array of time data. Defaults to None.
        global_times (Tuple[float, float], optional): Global time range. Defaults to None.
        top_n (int, optional): Number of top routes to display. Defaults to None.
        save_path (str, optional): Path to save the plot. Defaults to None.
        fig_name (str, optional): Name of the figure file. Defaults to None.
        show_legend (bool, optional): Whether to display the legend. Defaults to True.
        list_of_mmsis (list, optional): List of MMSI numbers to highlight. Defaults to None.

    Returns:
        None
    """
    min_l_w, max_l_w = 2, 10

    # Consolidate all routes into one list with their ranking and ship name
    all_routes = []
    for mmsi, routes in routes_dict.items():
        ship_name = df_ships[df_ships["mmsi"] == mmsi]["Ship Name"].values[0]
        ship_type = df_ships[df_ships["mmsi"] == mmsi]["General Type"].values[0]
        if mmsi in list_of_mmsis:
            for position, X_data in routes.items():
                all_routes.append((position, mmsi, ship_name, ship_type, X_data))

    # Sort the consolidated list by the ranking key (position)
    sorted_routes = sorted(all_routes, key=lambda item: item[0])
    n_routes = top_n if top_n is not None else len(sorted_routes)

    # Optionally limit to top_n routes
    if top_n is not None:
        sorted_routes = sorted_routes[:top_n]

    if loss is not None:
        normalize = mcolors.PowerNorm(
            gamma=0.5, vmin=np.min(loss[:top_n]), vmax=np.max(loss[:top_n])
        )  # non-linear normalization
        # normalize = mcolors.Normalize(vmin=np.min(loss[:top_n]), vmax=np.max(loss[:top_n])) # linear normalization
        cmap = cm.get_cmap("spring_r")
    elif time is not None or global_times is not None:
        if global_times is not None:
            start_time_global, end_time_global = global_times[0], global_times[1]
        else:
            start_time_global, end_time_global = np.min(time[:top_n]), np.max(time[:top_n])
        normalize = mcolors.Normalize(vmin=start_time_global, vmax=end_time_global)
        cmap = cm.get_cmap("viridis")
    else:
        # Colormap by number of routes
        cmap = cm.get_cmap("inferno")
        normalize = plt.Normalize(vmin=0, vmax=n_routes)

    # First, plot the explanatory legend
    if show_legend:
        ax.plot(
            [],
            [],
            label="# indicates rank by\nreconstruction error in window",
            linestyle="-",
            color="black",
        )  # Empty scatter for the explanation

    # Create a colormap with n_routes distinct colors
    tab10 = plt.get_cmap("tab10")
    # marker_pairs = [("o", "X"), ("s", "d"), ("^", "v")]  # group 0  # group 1  # group 2
    counter = 0
    custom_handles, custom_labels = [], []
    # Dictionary to store global start/end coords for each MMSI.
    mmsi_global_coords = {}

    # Loop over the sorted routes
    for i, (position, mmsi, ship_name, ship_type, X_data) in enumerate(sorted_routes):
        X_safe = X_data.clone().detach().numpy()

        mask = (X_safe[:, 0] == 0) & (X_safe[:, 1] == 0)  # mask for zero-padded points
        X_safe[mask] = np.nan
        X_safe = X_safe * unstandardize[1] + unstandardize[0]
        latitudes, longitudes = X_safe[:, 0], X_safe[:, 1]

        # Choose non zero-padded points for plotting
        valid_indices = [
            idx
            for idx, (lon, lat) in enumerate(zip(longitudes, latitudes))
            if not (np.isnan(lon) and np.isnan(lat))
        ]

        # Transform to EPSG:3857
        gdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy(longitudes, latitudes), crs="EPSG:4326")
        gdf = gdf.to_crs(epsg=3857)

        # Plot the original path
        points = [gdf.geometry[idx] for idx in valid_indices if not gdf.geometry[idx].is_empty]
        coords = [(point.x, point.y) for point in points]
        segments = [coords[j : j + 2] for j in range(len(coords) - 1)]

        # Use tab10 cycling: route_color = tab10(i % 10)
        # route_color = tab10(i % 10)
        # Determine marker pair from group: group = i mod 3
        # group = i % 3
        # start_marker, end_marker = marker_pairs[group]

        # Assign colors based on loss or time, if provided
        if loss is not None:
            error = loss[i, valid_indices]
            color = [cmap(normalize(e)) for e in error]
            zorder = [normalize(e) for e in error]
        elif time is not None:
            start_time, end_time = time[i, 0], time[i, 1]
            time_values = np.linspace(start_time, end_time, len(valid_indices))
            color = [cmap(normalize(t)) for t in time_values]
            zorder = [normalize(t) for t in time_values]
            if mmsi not in mmsi_global_coords:
                mmsi_global_coords[mmsi] = {
                    "start": coords[0],
                    "end": coords[-1],
                    "start_time": start_time,
                    "end_time": end_time,
                    "start_color": color[0],
                    "end_color": color[-1],
                    "rank": [str(position)],
                }
                counter += 1
            else:
                # Update the global start if this route starts earlier
                if start_time < mmsi_global_coords[mmsi]["start_time"]:
                    mmsi_global_coords[mmsi]["start"] = coords[0]
                    mmsi_global_coords[mmsi]["start_time"] = start_time
                    mmsi_global_coords[mmsi]["start_color"] = color[0]
                # Update the global end if this route ends later
                if end_time > mmsi_global_coords[mmsi]["end_time"]:
                    mmsi_global_coords[mmsi]["end"] = coords[-1]
                    mmsi_global_coords[mmsi]["end_time"] = end_time
                    mmsi_global_coords[mmsi]["end_color"] = color[-1]
                mmsi_global_coords[mmsi]["rank"].append(str(position))
        else:
            color = cmap(normalize(i))

        linewidth = (max_l_w + min_l_w) / 2  # min_l_w + (max_l_w - min_l_w) * (i + 1) / n_routes
        if loss is not None or time is not None:  # color trajectory according to loss/tome
            for j, (start, end) in enumerate(zip(coords[:-1], coords[1:])):
                zorder_inst = 1 + zorder[j]
                if j == 0 and show_legend:  # (show_legend or mmsi in incident_ships):
                    ax.plot(
                        [start[0], end[0]],
                        [start[1], end[1]],
                        color=color[j],
                        linestyle="-",
                        linewidth=linewidth,
                        zorder=zorder_inst,
                    )
                else:
                    ax.plot(
                        [start[0], end[0]],
                        [start[1], end[1]],
                        color=color[j],
                        linestyle="-",
                        linewidth=linewidth,
                        zorder=zorder_inst,
                    )
        else:
            lc = LineCollection(
                segments,
                colors=color,
                linewidth=linewidth,
                label=f"{position} {ship_name}",
                zorder=n_routes - i + 1,
            )
            ax.add_collection(lc)

    if (
        len(coords) > 0 and show_legend and loss is not None
    ):  # (show_legend or mmsi in incident_ships):
        start_coord = coords[0]
        end_coord = coords[-1]
        s = 50
        ax.scatter(
            start_coord[0],
            start_coord[1],
            c=tab10(counter),
            marker="o",
            s=s + 50,
            edgecolor="black",
            zorder=zorder_inst + 1,
        )
        ax.scatter(
            end_coord[0],
            end_coord[1],
            c=tab10(counter),
            marker="X",
            s=s + 50,
            edgecolor="black",
            zorder=zorder_inst + 1,
        )
        counter += 1
    elif show_legend and time is not None:
        s = 300
        custom_handles = []
        custom_labels = []
        start_marker_pairs = {232018267: "v", 219021240: "s"}
        for mmsi, info in mmsi_global_coords.items():
            start_coord = info["start"]
            end_coord = info["end"]
            start_color = info["start_color"]
            end_color = info["end_color"] if mmsi != 219021240 else "red"
            rank = info["rank"]
            # Plot the global markers only once for each MMSI
            ax.scatter(
                start_coord[0],
                start_coord[1],
                c=start_color,
                marker=start_marker_pairs[mmsi],
                s=s + 50,
                edgecolor="black",
                zorder=0,
            )
            if mmsi != 219021240:
                ax.scatter(
                    end_coord[0],
                    end_coord[1],
                    c=end_color,
                    marker=start_marker_pairs[mmsi],
                    s=s + 250,
                    edgecolor="black",
                    zorder=0,
                )
                handle = (
                    Line2D(
                        [],
                        [],
                        color=start_color,
                        marker=start_marker_pairs[mmsi],
                        markersize=24,
                        linestyle="None",
                        markeredgecolor="black",
                    ),
                    Line2D(
                        [],
                        [],
                        color=end_color,
                        marker=start_marker_pairs[mmsi],
                        markersize=24,
                        linestyle="None",
                        markeredgecolor="black",
                    ),
                )
            else:
                ax.plot(
                    end_coord[0],
                    end_coord[1],
                    c=end_color,
                    marker="o",
                    markersize=s / 10,
                    markeredgewidth=4,
                    fillstyle="none",
                    markerfacecolor="none",
                    markeredgecolor="red",
                    zorder=zorder_inst + 1,
                )
                handle = (
                    Line2D(
                        [],
                        [],
                        color=start_color,
                        marker=start_marker_pairs[mmsi],
                        markersize=24,
                        linestyle="None",
                        markeredgecolor="black",
                    ),
                    Line2D(
                        [],
                        [],
                        color="red",
                        marker="o",
                        markersize=24,
                        linestyle="None",
                        markeredgewidth=2,
                        fillstyle="none",
                        markerfacecolor="none",
                        markeredgecolor="red",
                    ),
                )

            # Add an arrow between the start and end markers in the legend
            arrow_handle = Line2D(
                [0], [0], color="black", marker=r"$\rightarrow$", markersize=18, linestyle="None"
            )

            # Combine the start marker, arrow, and end marker into a single handle
            combined_handle = (handle[0], arrow_handle, handle[1])

            # Join the rank positions into one string
            rank_str = ", ".join(rank)

            # Build the label; adjust as needed (here we only output the rank list and ship name)
            label = f"{rank_str}: {df_ships[df_ships['mmsi'] == mmsi]['Ship Name'].values[0]}"
            custom_handles.append(combined_handle)
            custom_labels.append(label)

    if loss is not None:  # Add loss colorbar
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("bottom", size="3%", pad=0.05)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=normalize)

        data_min, data_max = loss[:top_n].min(), loss[:top_n].max()

        cbar = plt.colorbar(sm, cax=cax, orientation="horizontal", fraction=0.01, pad=0.04)
        cbar.set_label(
            # f"MSE$_{{7\\%}}$ per Route for {ship_name}", fontsize=15
            "Point-wise error",
            fontsize=20,
        )
        tick_values = np.linspace(data_min, data_max, num=5)
        cbar.set_ticks(tick_values)
        cbar.set_ticklabels([f"{val:.2f}" for val in tick_values], fontsize=20)

        # Get the current colorbar position and shorten its width
        pos = cbar.ax.get_position()
        new_width = pos.width * 0.5  # reduce to 50% of original width
        new_x = pos.x0 + (pos.width - new_width) / 2  # center horizontally
        cbar.ax.set_position([new_x, pos.y0, new_width, pos.height])

        # Force a redraw (make sure to do this after any layout adjustments)
        ax.figure.canvas.draw_idle()
    if time is not None:  # Add time colorbar
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("bottom", size="2%", pad=0.05)
        # Create a colorbar as a gradient legend
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=normalize)
        sm.set_array([])

        # Define tick positions for the colorbar based on the time values
        tick_positions = np.linspace(start_time_global, end_time_global, num=5)
        tick_labels = [
            datetime.fromtimestamp(ts, tz=pytz.UTC).strftime("%y-%m-%d\n%H:%M")
            for ts in tick_positions
        ]

        cbar = plt.colorbar(sm, cax=cax, orientation="horizontal", fraction=0.005, pad=0.04)
        cbar.set_ticks(tick_positions)  # Set ticks on the colorbar
        cbar.set_ticklabels(
            tick_labels, fontsize=30
        )  # Set the tick labels to formatted datetime strings

        # Reduce the height of the vertical colorbar to 50% of its original height
        pos = cbar.ax.get_position()
        new_height = pos.height * 0.5  # 50% height
        new_y = pos.y0 + (pos.height - new_height) / 2  # center the colorbar vertically
        cbar.ax.set_position([pos.x0 / 2, new_y / 2, pos.width / 2, new_height / 2])
    if show_legend and len(list_of_mmsis) > 0:
        ax.legend(
            custom_handles,
            custom_labels,
            handler_map={tuple: HandlerTuple(ndivide=None)},
            title="Ranked by reconstruction loss",
            fontsize=30,
            title_fontsize=30,
            framealpha=0.6,
            facecolor="lightgrey",
        )
    # if show_legend:
    #     plt.title(
    #         f"TP Ship routes for {ship_name} ({specific_ship_type})\n$\\bf{{Numbered}}$ by worst overall reconstructions. Threshold: $\\mathbf{{{threshold:.2f}}}$",
    #         fontsize=20,
    #     )


def plot_ship_routes_as_dotes(
    ax: plt.Axes,
    X_train_type: np.ndarray,
    ship_type: str,
    opacity: float = 0.05,
    color: str = "navy",
    sample_frac: float = 1.0,
) -> None:
    """
    Plot ship routes as dots on a map using a specified Axes object.

    Parameters:
    - ax: The matplotlib Axes object to plot the ship routes on.
    - X_train_type (np.array): A numpy array containing ship coordinates,
      where each entry represents a ship's latitude and longitude.
    - ship_type (str): The type of ship being plotted.
    - opacity (float, optional): The opacity level of the plotted dots,
      default is 0.05.
    - color (str, optional): The color of the dots representing ship routes,
      default is "navy".
    - sample_frac (float, optional): Fraction of points to plot (0 < sample_frac <= 1.0).
      Default is 1.0 (plot all points).

    Returns:
    None
    """

    # Create a GeoDataFrame for the original data points
    gdf = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(
            X_train_type[:, :, 1].flatten(), X_train_type[:, :, 0].flatten()
        ),
        crs="EPSG:4326",
    )

    # Reproject to EPSG:3857 for compatibility with basemap
    gdf = gdf.to_crs(epsg=3857)

    # Filter out zero-padded points
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()]

    # Randomly sample a fraction of the points
    if 0 < sample_frac < 1.0:
        gdf = gdf.sample(frac=sample_frac, random_state=None)

    # Use ax.scatter to customize markers
    ax.scatter(
        gdf.geometry.x,  # X coordinates (longitude)
        gdf.geometry.y,  # Y coordinates (latitude)
        color=color,
        alpha=opacity,
        s=1,
        zorder=0,
    )

    legend_handle = ax.scatter(
        [],
        [],  # Empty data for the legend marker
        label=f"Reference distribution for {ship_type} type",
        color=color,
        s=30,  # Set size for the legend marker
        marker="o",  # Use the same marker style
        alpha=1,  # Full opacity for the legend
    )

    # Show legend
    ax.legend(handles=[legend_handle], loc="upper right")


def plot_cables(ax) -> None:
    """
    Plot two undersea cables on the given axis.

    Parameters:
    ax (matplotlib.axes.Axes): The axis to plot the cables on.

    Returns:
    None
    """
    # lefft
    left_coords = [
        (16.40, 69.31),
        (16.41, 69.42),
        (16.39, 69.44),
        (15.67, 69.49),
        (15.56, 69.52),
        (15.50, 69.58),
        (15.36, 69.628),
        (14.85, 69.64),
        (14.53, 69.73),
        (13.96, 70.49),
        (10.81, 71.90),
        (9.50, 72.90),
        (10.39, 74.33),
        (10.40, 75.01),
        (9.99, 76.2),
        (9.7, 76.4),
        (8.8, 77.3),
        (8.7, 77.5),
        (7.85, 77.6),
        (7.6, 77.75),
        (7.9, 78.2),
        (8, 78.3),
        (8.5, 78.35),
        (9.4, 78.33),
        (10, 78.27),
        (12.0, 78.08),
        (14.0, 78.15),
    ]

    right_coords = [
        (16.44, 69.31),
        (16.45, 69.43),
        (16.39, 69.45),
        (15.64, 69.51),
        (15.59, 69.53),
        (15.54, 69.59),
        (15.38, 69.635),
        (14.97, 69.67),
        (14.54, 69.93),
        (14.30, 70.52),
        (10.89, 72.08),
        (10.09, 72.94),
        (10.73, 74.33),
        (10.67, 75.02),
        (10.26, 76.27),
        (10.0, 76.4),
        (9.9, 76.7),
        (9.2, 77.2),
        (8.9, 77.5),
        (8.2, 77.6),
        (7.8, 77.75),
        (8.05, 78.2),
        (8.5, 78.25),
        (9.5, 78.3),
        (10, 78.25),
        (12.15, 78.02),
        (14.0, 78.12),
    ]

    # Convert the curved lines to the correct CRS (EPSG:3857)
    gdf_line1 = gpd.GeoDataFrame(geometry=[LineString(left_coords)], crs="EPSG:4326").to_crs(
        epsg=3857
    )
    gdf_line2 = gpd.GeoDataFrame(geometry=[LineString(right_coords)], crs="EPSG:4326").to_crs(
        epsg=3857
    )

    line1 = gdf_line1.geometry.iloc[0]
    line2 = gdf_line2.geometry.iloc[0]

    # Plot the curved lines
    ax.plot(
        *line1.xy,
        color="black",
        linestyle="dashed",
        linewidth=1.5,
        label="Twin Svalbard Undersea Cable System",
        alpha=0.75,
        zorder=0,
    )
    ax.plot(*line2.xy, color="black", linestyle="dashed", linewidth=1.5, alpha=0.75, zorder=0)


def plot_model_umap(
    root_path: str,
    model_name: str,
    X_data: np.ndarray,
    y: np.ndarray,
    category_mapping: Dict[int, str],
    x_mean: np.ndarray,
    x_std: np.ndarray,
    ax: Optional[plt.Axes] = None,
    save_path: Optional[str] = None,
    n_neighbors: int = 10,
    min_dist: float = 0.99,
    learning_rate: float = 1.0,
    random_state: int = 42,
    fontsize: int = 35,
    data_size: int = 20,
    proto_size: int = 250,
    proto_marker: str = "p",
    proto_linewidth: float = 1,
    auc: Optional[float] = None,
) -> None:
    """
    Plot UMAP of latent space for a single model, colored by class, with pantypes/pantypes overlaid.
    """

    loss_name_map = {
        "ablation_L_fast_Svalbard": r"$\mathcal{L}_{\mathrm{fast}}$",
        "ablation_L_land_Svalbard": r"$\mathcal{L}_{\mathrm{land}}$",
        "ablation_L_phys_Svalbard": r"$\mathcal{L}_{\mathrm{phys}}$",
        "ablation_L_slow_Svalbard": r"$\mathcal{L}_{\mathrm{slow}}$",
        "ablation_L_std_Svalbard": r"$\mathcal{L}_{\mathrm{std}}$",
        "ablation_crs_ent_Svalbard": r"$\mathcal{L}_{\mathrm{pred}}$",
        "ablation_kl_Svalbard": r"$\mathcal{L}_{\mathrm{KL}}$",
        "ablation_orth_Svalbard": r"$\mathcal{L}_{\mathrm{orth}}$",
        "ablation_proto_Svalbard": r"$\mathcal{L}_{\mathrm{pan}}$",
        "ablation_recon_Svalbard": r"$\mathcal{L}_{\mathrm{recon}}$",
        "ablation_vol_Svalbard": r"$\mathcal{L}_{\mathrm{vol}}$",
        "ablation_baseline_Svalbard": "SEAuAIS (baseline)",
        "best_model_Svalbard": "SEAuAIS (baseline)",
    }

    # 1) load config
    cfg_path = root_path + (
        "config/Svalbard_model_config.json"
        if model_name.startswith("best_model")
        else f"config/ablation_configs/{model_name}.json"
    )
    cfg = ModelConfigLoader.from_json(cfg_path).get_model_params(model_name)
    params = {
        k: cfg[k]
        for k in [
            "n_features",
            "latent_dim",
            "seq_len",
            "pred_len",
            "n_layers",
            "n_heads",
            "dim_feedforward",
            "num_classes",
            "num_pantypes",
            "network_mode",
            "dropout_rate",
        ]
    }
    params.update(
        activation_function=cfg.get("activation_function", "relu"), means=x_mean, stds=x_std
    )
    net = define_model(params)
    ckpt = torch.load(
        os.path.join(root_path, "models", model_name, "lowest_test_recon_model.pth"),
        map_location="cpu",
        weights_only=True,
    )
    net.load_state_dict(ckpt)
    net.eval()

    # 2) run forward to get z
    with torch.no_grad():
        *_, z_tensor, _, _ = net(
            torch.from_numpy(X_data).float(),
            torch.from_numpy(y).long(),
            is_train=False,
            is_elim=False,
        )
    z = z_tensor.cpu().numpy()  # (n_samples, latent_dim)

    # 2b) get pantypes/pantypes in latent space
    centers = net.get_pantypes().numpy()
    num_classes = cfg["num_classes"]
    K = num_classes
    M = int(centers.shape[0] / K)
    proto_class = np.zeros(len(centers), dtype=int)
    for k in range(K):
        for m in range(M):
            proto_class[k * M + m] = k

    # 3) UMAP: fit on both data and pantypes so they're in the same space
    z_with_protos = np.concatenate([z, centers])
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        learning_rate=learning_rate,
        random_state=random_state,
    )
    embedding = reducer.fit_transform(z_with_protos)
    embedding_data = embedding[: len(z)]
    embedding_proto = embedding[len(z) :]

    # 4) Prepare colormap and legend
    if isinstance(category_mapping, dict):
        cats = list(category_mapping.values())
        # cat_keys = list(category_mapping.keys())
    else:
        cats = list(category_mapping)
        # cat_keys = list(range(len(cats)))
    y_flat = np.array(y).flatten()
    unique, _ = np.unique(y_flat, return_counts=True)
    # fractions = counts / counts.sum()
    # cat_df = pd.DataFrame({"Class": unique, "Count": counts, "Fraction": fractions})
    # cats_present = [cats[k] if k < len(cats) else str(k) for k in unique]
    # new_cats = [f"{cats_present[i]}\n(n={cat_df['Count'].iloc[i]})" for i in range(len(unique))]
    num_classes_plot = len(unique)

    map_col = ListedColormap(plt.cm.Set2.colors[1 : len(cats) + 1])

    # at plotting time:
    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(20, 18))
        created_fig = True
    else:
        fig = ax.get_figure()
    # Plot data points
    ax.scatter(
        embedding_data[:, 0],
        embedding_data[:, 1],
        c=y_flat,
        cmap=map_col,
        s=data_size,
        alpha=0.8,
        label="Data",
    )
    ax.scatter(
        embedding_proto[:, 0],
        embedding_proto[:, 1],
        c=proto_class,
        cmap=map_col,
        s=proto_size,
        marker=proto_marker,
        edgecolors="black",
        linewidth=proto_linewidth,
        alpha=1,
        label="Pantypes",
    )

    # Colorbar legend
    norm = BoundaryNorm(np.arange(num_classes_plot + 1) - 0.5, num_classes_plot)
    mappable = plt.cm.ScalarMappable(cmap=map_col, norm=norm)
    mappable.set_array([])

    # Remove axes
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    pretty_name = loss_name_map.get(model_name, model_name)
    title = f"UMAP of ablated loss term {pretty_name}"
    if auc is not None:
        title += f"  (AUC: {auc:.2f})"
    ax.set_title(title, fontsize=fontsize)

    if created_fig and save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig, ax, mappable


def plot_multi_model_selected_pantypes_vs_baseline(
    root_path: str,
    model_pantypes_dict: Dict[str, List[int]],
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    y_anomaly: np.ndarray,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    map_bounds: Dict[str, float],
    fig_save_path: str,
    top_points: Optional[int] = None,
    legend_title: str = "Model Comparison",
) -> None:
    """
    Plot selected pantypes for multiple models, overlaying the corresponding baseline pantype in grey.
    Uses a colorblind‐safe tab10 palette and unique markers per model.
    """

    # helper to load model, compute AUC & pantypes
    def load_proto_and_auc(name):
        cfg_path = (
            os.path.join(root_path, "config", "Svalbard_model_config.json")
            if name.startswith("best_model")
            else os.path.join(root_path, "config", "ablation_configs", f"{name}.json")
        )
        cfg = ModelConfigLoader.from_json(cfg_path).get_model_params(name)
        params = {
            k: cfg[k]
            for k in [
                "n_features",
                "latent_dim",
                "seq_len",
                "pred_len",
                "n_layers",
                "n_heads",
                "dim_feedforward",
                "num_classes",
                "num_pantypes",
                "network_mode",
                "dropout_rate",
            ]
        }
        params.update(
            activation_function=cfg.get("activation_function", "relu"), means=x_mean, stds=x_std
        )
        net = define_model(params)
        ckpt = torch.load(
            os.path.join(root_path, "models", name, "lowest_test_recon_model.pth"),
            map_location="cpu",
            weights_only=True,
        )
        net.load_state_dict(ckpt)
        net.eval()
        with torch.no_grad():
            sl = -cfg.get("pred_len", 0)
            inp = X_test if sl == 0 else X_test[:, :sl, :]
            _, decoded, *_ = net(inp, y_test, is_train=False, is_elim=False)
            rec = (inp.numpy() - decoded.cpu().numpy()) ** 2
            rec[inp.numpy() == 0] = 0
            if top_points:
                sums = rec.sum(-1)
                loss = np.array(
                    [
                        (
                            np.mean(np.sort(s[s > 0])[-min(top_points, len(s[s > 0])) :])
                            if np.any(s > 0)
                            else 0
                        )
                        for s in sums
                    ]
                )
            else:
                masked = np.ma.masked_equal(rec.sum(-1), 0)
                loss = np.ma.mean(masked, axis=1).filled(0)
            auc = roc_auc_score(y_anomaly, loss)
        proto = net.get_pantype_decoded().detach().numpy() * x_std + x_mean
        return proto, auc

    loss_name_map = {
        "ablation_L_fast_Svalbard": r"$\mathcal{L}_{\mathrm{fast}}$",
        "ablation_L_land_Svalbard": r"$\mathcal{L}_{\mathrm{land}}$",
        "ablation_L_phys_Svalbard": r"$\mathcal{L}_{\mathrm{phys}}$",
        "ablation_L_slow_Svalbard": r"$\mathcal{L}_{\mathrm{slow}}$",
        "ablation_L_std_Svalbard": r"$\mathcal{L}_{\mathrm{std}}$",
        "ablation_crs_ent_Svalbard": r"$\mathcal{L}_{\mathrm{pred}}$",
        "ablation_kl_Svalbard": r"$\mathcal{L}_{\mathrm{KL}}$",
        "ablation_orth_Svalbard": r"$\mathcal{L}_{\mathrm{orth}}$",
        "ablation_proto_Svalbard": r"$\mathcal{L}_{\mathrm{pan}}$",
        "ablation_recon_Svalbard": r"$\mathcal{L}_{\mathrm{recon}}$",
        "ablation_vol_Svalbard": r"$\mathcal{L}_{\mathrm{vol}}$",
        "ablation_baseline_Svalbard": "SEAuAIS (baseline)",
        "best_model_Svalbard": "Baseline",
    }

    palette = plt.get_cmap("tab10")
    model_to_color = {
        "best_model_Svalbard": palette(7),
        "ablation_L_land_Svalbard": palette(1),
        "ablation_L_fast_Svalbard": palette(4),
        "ablation_L_slow_Svalbard": palette(3),
        "ablation_vol_Svalbard": palette(2),
        "ablation_L_phys_Svalbard": palette(5),
        "ablation_recon_Svalbard": palette(6),
        "ablation_L_std_Svalbard": palette(0),
        "ablation_proto_Svalbard": palette(8),
    }

    # baseline first
    baseline = "best_model_Svalbard"
    proto_base, auc_base = load_proto_and_auc(baseline)

    # prepare palette & markers
    markers = ["o", "^", "s", "D"]
    fig, ax = plt.subplots(figsize=(20, 18))
    minx, maxx = map_bounds["minx"], map_bounds["maxx"]
    miny, maxy = map_bounds["miny"], map_bounds["maxy"]
    arrow_scale = ((maxx - minx) + (maxy - miny)) / 2 / 40
    arrow_step = 45
    marker_step = 15
    marker_size = 75

    legend_handles = [
        ax.scatter(
            [],
            [],
            color=model_to_color[baseline],
            marker=markers[0],
            s=400,
            edgecolors="k",
            label=f"{loss_name_map[baseline]} (AUC: {auc_base:.2f})",
        )
    ]

    # --- PRECOMPUTE ONE GLOBAL SOG NORMALIZER FOR FAST/SLOW MODELS ---
    special_keys = ["ablation_L_slow_Svalbard", "ablation_L_fast_Svalbard"]
    present = [m for m in model_pantypes_dict if m in special_keys]
    if present:
        all_sog = []
        for name in present:
            proto_tmp, _ = load_proto_and_auc(name)
            for idx in model_pantypes_dict[name]:
                mask = proto_tmp[idx, :, 2] != 0
                if mask.any():
                    all_sog.append(proto_tmp[idx, mask, 2])
        if all_sog:
            all_sog = np.concatenate(all_sog)
            from matplotlib.colors import Normalize

            norm = Normalize(vmin=all_sog.min(), vmax=all_sog.max())
            sog_cmap = plt.cm.jet
    else:
        norm = None
        sog_cmap = None

    for i, (model_name, pantypes) in enumerate(model_pantypes_dict.items(), start=1):
        proto, auc = load_proto_and_auc(model_name)
        color = model_to_color[model_name]
        marker = markers[i]
        label = f"{loss_name_map.get(model_name, model_name)} (AUC: {auc:.2f})"
        special_sog = model_name in ["ablation_L_slow_Svalbard", "ablation_L_fast_Svalbard"]

        marker_step = marker_step * 2 if special_sog else marker_step
        # for each selected pantype index
        for idx in pantypes:
            # baseline track
            lat0, lon0 = proto_base[idx, :, 0], proto_base[idx, :, 1]
            m0 = (lat0 != 0) & (lon0 != 0)
            if m0.any():
                g0 = gpd.GeoDataFrame(
                    geometry=gpd.points_from_xy(lon0[m0], lat0[m0]), crs="EPSG:4326"
                ).to_crs(epsg=3857)
                coords = np.array(LineString([pt.coords[0] for pt in g0.geometry]).coords)
                segs = [coords[j : j + 2] for j in range(len(coords) - 1)]
                if special_sog:
                    sog = proto_base[idx, m0, 2]
                    # mid‐segment values
                    color_vals = 0.5 * (sog[:-1] + sog[1:])
                    lc = LineCollection(segs, cmap=sog_cmap, linewidths=3, alpha=0.8, zorder=3)
                    lc.set_array(color_vals)
                    ax.add_collection(lc)
                else:
                    ax.add_collection(
                        LineCollection(
                            segs,
                            colors=model_to_color[baseline],
                            linewidths=1.7,
                            alpha=0.8,
                            zorder=3,
                        )
                    )
                    # ↳ baseline markers on the line
                ax.scatter(
                    g0.geometry.x.values[::marker_step],
                    g0.geometry.y.values[::marker_step],
                    c=model_to_color[baseline],
                    marker=markers[0],
                    edgecolors="k",
                    s=marker_size,
                    zorder=1,
                )
                # ↳ baseline COG-arrows
                cog0 = np.deg2rad(proto_base[idx, m0, 3])
                xs0, ys0 = g0.geometry.x.values, g0.geometry.y.values
                for x0, y0, a in zip(xs0[::arrow_step], ys0[::arrow_step], cog0[::arrow_step]):
                    ax.add_patch(
                        FancyArrowPatch(
                            (x0, y0),
                            (x0 + np.sin(a) * arrow_scale, y0 + np.cos(a) * arrow_scale),
                            arrowstyle="Fancy",
                            mutation_scale=17,
                            facecolor=model_to_color[baseline],
                            edgecolor="k",
                            lw=0.5,
                            zorder=2,
                        )
                    )
            # model track
            lat, lon = proto[idx, :, 0], proto[idx, :, 1]
            m = (lat != 0) & (lon != 0)
            if not m.any():
                continue
            g = gpd.GeoDataFrame(
                geometry=gpd.points_from_xy(lon[m], lat[m]), crs="EPSG:4326"
            ).to_crs(epsg=3857)
            coords = np.array(LineString([pt.coords[0] for pt in g.geometry]).coords)
            segs = [coords[j : j + 2] for j in range(len(coords) - 1)]
            if special_sog:
                sog = proto[idx, m, 2]
                # mid‐segment values
                color_vals = 0.5 * (sog[:-1] + sog[1:])
                lc = LineCollection(segs, cmap=sog_cmap, linewidths=3, alpha=0.8, zorder=10 + i)
                lc.set_array(color_vals)
                ax.add_collection(lc)
            else:
                ax.add_collection(
                    LineCollection(segs, colors=[color], linewidths=1.7, alpha=1.0, zorder=10 + i)
                )
            # arrows
            cog = np.deg2rad(proto[idx, m, 3])
            xs, ys = g.geometry.x.values, g.geometry.y.values
            for x0, y0, a in zip(xs[::arrow_step], ys[::arrow_step], cog[::arrow_step]):
                dx, dy = np.sin(a) * arrow_scale, np.cos(a) * arrow_scale
                ax.add_patch(
                    FancyArrowPatch(
                        (x0, y0),
                        (x0 + dx, y0 + dy),
                        arrowstyle="Fancy",
                        mutation_scale=17,
                        facecolor=color,
                        edgecolor="k",
                        lw=1,
                        zorder=6 + i,
                    )
                )
            # ↳ model markers on the line
            ax.scatter(
                g.geometry.x.values[::marker_step],
                g.geometry.y.values[::marker_step],
                c=color,
                marker=marker,
                edgecolors="k",
                s=marker_size,
                zorder=5 + i,
            )

        legend_handles.append(
            ax.scatter([], [], color=color, marker=marker, s=400, edgecolors="k", label=label)
        )

    # finalize
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_axis_off()
    ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik, zorder=0)
    cog_arrow = FancyArrowPatch(
        (0, 0),
        (0.25, 0),
        arrowstyle="Fancy",
        mutation_scale=17,
        facecolor="k",
        edgecolor="k",
        lw=1,
    )

    cog_arrow.set_label("COG")
    legend_handles.append(cog_arrow)
    ax.legend(
        handles=legend_handles,
        handler_map={
            MarkerTuple: HandlerTuple(ndivide=None),
            ArrowTuple: HandlerArrowTuple(),
            FancyArrowPatch: HandlerArrow(),
        },
        title=legend_title,
        loc="upper right",
        fontsize=30,
        title_fontsize=30,
        framealpha=0.75,
        facecolor="lightgrey",
    )

    artists_to_include = []
    if sog_cmap is not None:
        # Create a ScalarMappable for the shared SOG norm & cmap
        sm = plt.cm.ScalarMappable(cmap=sog_cmap, norm=norm)
        sm.set_array([])

        # Manually add a new axes for the colorbar at the bottom of the figure
        # [left, bottom, width, height] in figure-relative coordinates
        cax = fig.add_axes([0.67, 0.16, 0.2, 0.01])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")

        # force ticks exactly at min/max
        cb.set_ticks([norm.vmin, norm.vmax])
        cb.set_ticklabels([f"{norm.vmin:.2f}", f"{norm.vmax:.2f}"], fontsize=25)
        cb.set_label("Speed Over Ground (knots)", fontsize=25)

        # Add the colorbar and its label to the list of artists to save
        artists_to_include.append(cb.ax)

    os.makedirs(os.path.join(fig_save_path, "ablations_multi"), exist_ok=True)
    ablation_short = ""
    if model_name.startswith("ablation_") and model_name.endswith("_Svalbard"):
        ablation_short += model_name[len("ablation_") : -len("_Svalbard")] + "_"

    out = os.path.join(fig_save_path, "ablations_multi", f"{ablation_short}_vs_baseline.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.show()


# ============================================================================
# EXPERIMENTAL/DEPRECATED PLOTTING FUNCTIONS
# ============================================================================
# The functions below are experimental, deprecated, or not actively used.
# They include: plot_recon_dist_with_threshold_transform, plot_recon_mean_dist,
# plot_single_ship_route, plot_single_ship_route_loss, plot_single_ship_route_from_X,
# plot_mean_ship_route, plot_greyed_pantypes, plot_ship_inference3,
# plot_ablation_pantypes_grouped, plot_ablation_vs_baseline_pantypes,
# plot_multi_model_multi_pantype, etc.


def plot_recon_dist_with_threshold_transform(
    X_data: torch.Tensor,
    y: torch.Tensor,
    y_mmsi: np.ndarray,
    X_ref: torch.Tensor,
    y_ref: torch.Tensor,
    y_mmsi_ref: np.ndarray,
    model: torch.nn.Module,
    ships_of_interest: Dict[int, Dict[str, str]],
    timeframe: List[float],
    df_ships: pd.DataFrame,
    threshold: float,
    y_anomaly: np.ndarray,
    top_points: int = 25,
    save_path: Optional[str] = None,
    fig_name: Optional[str] = None,
    pred_len: int = 0,
    transform: Optional[Dict] = None,
) -> Dict[str, List[int]]:
    """
    This function has not been tested or updated in a while.

    Plot the reconstruction distribution of ship routes and identify anomalies based on reconstruction errors.

    This function visualizes the reconstruction loss of ship routes, highlighting anomalies
    by comparing reconstruction errors against a specified threshold. It uses a neural network
    model to decode input sequences and calculates reconstruction losses. The function also
    applies a Box-Cox transformation to the losses and plots a histogram with dynamic binning.
    Anomalies are identified and plotted, with additional annotations for precision and recall
    metrics. The plot can be saved to a specified path.

    Parameters:
        X_data (torch.tensor): Input data tensor.
        y (torch.tensor): Target data tensor.
        y_mmsi (np.array): Array of MMSI numbers.
        X_ref (torch.tensor): Reference input data tensor.
        y_ref (torch.tensor): Reference target data tensor.
        y_mmsi_ref (np.array): Array of MMSI numbers for reference data.
        model (torch.nn.Module): Neural network model.
        ships_of_interest (dict): Dictionary of MMSI numbers of ships of interest.
        timeframe (list): List containing the timeframe for the data.
        df_ships (pd.DataFrame): DataFrame containing ship information.
        threshold (float): Threshold for anomaly detection.
        y_anomaly (np.array): Array indicating true anomaly labels.
        top_points (int, optional): Number of top reconstructed ships to display. Defaults to 25.
        save_path (str, optional): Path to save the plot. Defaults to None.
        fig_name (str, optional): Name of the figure file. Defaults to None.
        pred_len (int, optional): Length of prediction sequence. Defaults to 0.
        transform (dict, optional): Parameters for Box-Cox transformation. Defaults to None.

    Returns:
        dict: Dictionary containing MMSI numbers of top reconstructed ships and false negatives.
    """
    slice = -pred_len if pred_len != 0 else None
    _, decoded, pred_seq, _, _, _, _, _, _ = model(
        X_data[:, :slice, :], y, is_train=False, is_elim=False
    )

    rec_loss = (X_data[:, :slice, :].numpy() - decoded.cpu().detach().numpy()) ** 2
    rec_loss[X_data[:, :slice, :] == 0] = 0

    if top_points:
        # Compute combined reconstruction loss for all features at each time point
        combined_rec_loss = np.sum(rec_loss, axis=2)  # Shape: (num_sequences, time_points)
        if pred_seq is not None:
            pred_loss = (X_data[:, slice:, :].numpy() - pred_seq.cpu().detach().numpy()) ** 2
            combined_pred_loss = np.mean(
                np.sum(pred_loss, axis=2), axis=1
            )  # Shape: (num_sequences, time_points)
        else:
            combined_pred_loss = 0
        # Compute the mean of the highest N combined reconstruction loss values for each sequence
        # The final total reconstruction loss is the mean of the highest combined losses for each sequence
        total_rec_loss = np.mean(np.sort(combined_rec_loss, axis=1)[:, -top_points:], axis=1)
        total_rec_loss = total_rec_loss + combined_pred_loss
    else:
        total_rec_loss = np.sum(np.mean(rec_loss, axis=1), axis=1)
    # unique_numbers = np.unique(y_mmsi)
    # recon_mmsi = [np.mean(total_rec_loss[y_mmsi == mmsi])
    #               for mmsi in unique_numbers]
    from scipy.stats import boxcox

    def apply_boxcox(
        data,
        lambda_val=transform["lambda"],
        min_val=transform["min_val"],
        max_val=transform["max_val"],
    ):
        # Box-Cox transformation requires positive data
        # data = data[data > 0]
        # Box-Cox transformation
        transformed_data = boxcox(data, lmbda=lambda_val)

        transformed_data = (transformed_data - min_val) / (max_val - min_val)

        return transformed_data

    total_rec_loss = apply_boxcox(total_rec_loss)
    styles_ships_of_interest = {
        273418680: {"color": "firebrick", "marker": "o"},  # melkart
        273550600: {"color": "navy", "marker": "v"},  # yagry
        277558000: {"color": "peru", "marker": "P"},  # LOKYS
    }

    # marker_styles = ["p", "s", "*", "h", "D"]  # Pentagon  # Square  # Star  # Hexagon  # Diamond

    # colors = ["darkmagenta", "darkgreen", "slategray", "darkred", "steelblue"]

    s = 100
    lwidth = 0.75

    plt.figure(figsize=(16, 8))

    # Determine the number of bins dynamically using Sturges' formula or Freedman-Diaconis rule
    n = len(total_rec_loss)

    # Option 1: Sturges' formula
    sturges_bins = int(np.ceil(np.log2(n) + 1))

    # Option 2: Freedman-Diaconis rule
    iqr = np.subtract(*np.percentile(total_rec_loss, [75, 25]))
    bin_width = 2 * iqr / np.cbrt(n)
    freedman_bins = int(np.ceil((np.max(total_rec_loss) - np.min(total_rec_loss)) / bin_width))

    # Choose the number of bins based on the method you prefer (use min to prevent too many bins)
    num_bins = max(1, max(sturges_bins * 3, freedman_bins * 3))

    hist_values, bin_edges, _ = plt.hist(
        total_rec_loss,
        bins=num_bins,
        color="cornflowerblue",
        density=False,
        alpha=0.9,
        label=f"Histogram of {len(total_rec_loss)} route observations",
        zorder=0,
        edgecolor="black",
    )

    plt.axvline(
        x=threshold,
        color="black",
        linestyle="--",
        linewidth=2,
        label=f"Threshold = {threshold:.2f}",
    )

    # Calculate bin centers for interpolation
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    sort_recon = np.sort(total_rec_loss)[::-1]
    sort_indices = np.argsort(total_rec_loss)[::-1]
    sort_mmsi = y_mmsi[sort_indices]

    true_labels = y_anomaly[sort_indices]

    top_recon_dict = {}

    # Calculate recall at optimal threshold
    predicted_labels = (sort_recon >= threshold).astype(int)
    recall = recall_score(true_labels, predicted_labels)
    precision = precision_score(true_labels, predicted_labels)
    print(f"Recall at optimal threshold ({threshold:.2f}): {recall:.2f}")

    conf_colors = {
        (1, 1): "darkgreen",  # TP (green)
        (1, 0): "darkorange",  # FN (orange)
        (0, 1): "darkred",  # FP (red)
        (0, 0): "navy",  # TN (blue)
    }

    ships_of_interest_counter = 0
    # placement = 0
    # top_indices_mmsi = np.argsort(total_rec_loss)[::-1][np.isin(y_mmsi[np.argsort(total_rec_loss)[::-1]], mmsi_top)]

    # top_indices_mmsi = np.argsort(total_rec_loss)[np.isin(y_mmsi,mmsi_top)][::-1]

    # mmsi_full = y_mmsi[top_indices_mmsi]

    top_recon_dict = {}
    mmsi_placement = {}
    legend_labels = {}
    ship_routes_pos = {}

    predicted_labels_bool = np.array(predicted_labels, dtype=bool)
    for i, (recon, mmsi) in enumerate(
        zip(sort_recon[predicted_labels_bool], sort_mmsi[predicted_labels_bool])
    ):
        mmsi = int(mmsi)
        color = (
            conf_colors[(1, 1)] if predicted_labels[i] == true_labels[i] else conf_colors[(0, 1)]
        )
        marker = styles_ships_of_interest[mmsi]["marker"] if mmsi in ships_of_interest else "s"
        ships_of_interest_counter += 1 if marker == "s" else 0

        x = recon

        name = df_ships["Ship Name"][df_ships["mmsi"] == mmsi].values[0]
        temp_ship_route = {int(i + 1): X_data[sort_indices[i]]}
        if mmsi in mmsi_placement:
            if color in mmsi_placement[mmsi]:
                ship_routes_pos[mmsi].update(temp_ship_route)
                # ship_routes_pos[mmsi] = torch.cat((ship_routes_pos[mmsi],temp_torch), dim=0)  # Concatenating into one large tensor
                mmsi_placement[mmsi][color] += f", {i+1}"
            else:
                ship_routes_pos[mmsi].update(temp_ship_route)
                # ship_routes_pos[mmsi] = temp_torch
                mmsi_placement[mmsi][color] = f"{i+1}"
        else:
            mmsi_placement[mmsi] = {}
            ship_routes_pos[mmsi] = temp_ship_route.copy()
            # ship_routes_pos[mmsi] = temp_torch
            mmsi_placement[mmsi][color] = f"{i+1}"

        marker_y = np.interp(x, bin_centers, hist_values)
        plt.plot([x, x], [0, marker_y], linestyle="--", color="black", linewidth=lwidth, zorder=1)

        # Only assign label if this is the last occurrence in the loop
        label = f"{mmsi_placement[mmsi][color]}: None"
        # label = f"{mmsi_placement[mmsi][color]}: {name}"
        plt.scatter(x, marker_y, c=color, marker=marker, s=s, zorder=2)

        # Store the latest label for each mmsi for use in the legend
        legend_labels[mmsi] = (color, marker, label)

        # Update top reconstruction dictionary
        top_recon_dict[mmsi] = top_recon_dict.get(mmsi, 0) + x

    print(f"Number of ships classified as anomalies: {len(mmsi_placement)}")
    # Create the legend with only the latest label for each mmsi
    for color, marker, label in legend_labels.values():
        plt.scatter([], [], c=color, marker=marker, s=s, label=label)

    mmsi_placement = {}
    legend_labels = {}
    ship_routes_false_neg = {}
    for mmsi, name in ships_of_interest.items():
        # IDs = np.where(y_mmsi == mmsi)[0]
        # worst_recon = np.where(np.isin(sort_indices, IDs))[0]
        IDs = np.where((sort_mmsi == mmsi) & (sort_recon < threshold))[0]
        # zip(sort_recon[sort_mmsi==mmsi], range(len(sort_recon))[sort_mmsi==mmsi])
        for ID in IDs:
            temp_ship_route = {int(ID + 1): X_data[sort_indices[ID]]}
            # color = styles_ships_of_interest[ship]["color"]
            marker = styles_ships_of_interest[mmsi]["marker"]

            # Create a custom vertical dashed line
            x = sort_recon[ID]  # X-coordinate of the vertical line
            color = conf_colors[(true_labels[ID], int(x > threshold))]
            if mmsi in ship_routes_false_neg and color == "darkorange":
                ship_routes_false_neg[mmsi].update(temp_ship_route)
            elif mmsi not in ship_routes_false_neg and color == "darkorange":
                ship_routes_false_neg[mmsi] = temp_ship_route.copy()

            if mmsi in mmsi_placement:
                if color in mmsi_placement[mmsi]:
                    # ship_routes_pos[mmsi] = torch.cat((ship_routes_pos[mmsi],temp_torch), dim=0)  # Concatenating into one large tensor
                    mmsi_placement[mmsi][color] += f", {ID+1}"
                else:
                    # ship_routes_pos[mmsi] = temp_torch
                    mmsi_placement[mmsi][color] = f"{ID+1}"
            else:
                mmsi_placement[mmsi] = {}
                mmsi_placement[mmsi][color] = f"{ID+1}"

            # if placement == worst_recon[0]:
            marker_y = np.interp(x, bin_centers, hist_values)
            plt.plot(
                [x, x],
                [0, marker_y],
                linestyle="--",
                color="black",
                linewidth=lwidth,
                zorder=1,
            )
            # Only assign label if this is the last occurrence in the loop
            label = f"{mmsi_placement[mmsi][color]}: {name}"
            label = f"{mmsi_placement[mmsi][color]}: None"
            plt.scatter(x, marker_y, c=color, marker=marker, s=s, zorder=2)
            # Store the latest label for each mmsi for use in the legend
            legend_labels[mmsi] = (color, marker, label)
            # else:
            # marker_y = np.interp(x, bin_centers, hist_values)
            # plt.plot(
            #     [x, x],
            #     [0, marker_y],
            #     linestyle="--",
            #     color="black",
            #     linewidth=lwidth,
            #     zorder=1,
            # )
            # plt.scatter(x, marker_y, c=color, marker=marker, s=s, zorder=2)
        # Create the legend with only the latest label for each mmsi

    sorted_data = sorted(
        mmsi_placement.items(),  # Sort items (ID, {line_color: label_str})
        key=lambda item: item[1][list(item[1].keys())[0]],  # Sort by label_str
    )
    for mmsi, mmsi_dict in sorted_data:
        for color, label in mmsi_dict.items():
            marker = styles_ships_of_interest[mmsi]["marker"]
            # plt.scatter(
            #     [], [], c=color, marker=marker, s=s, label=f"{label}: {ships_of_interest[mmsi]}"
            # )
            plt.scatter([], [], c=color, marker=marker, s=s, label=f"{label}: None")

    # for color, marker, label in legend_labels.values():
    # plt.scatter([], [], c=color, marker=marker, s=s, label=label)

    if X_ref is not None:
        _, decoded_ref, _, _, _, _, _, _ = model(X_ref, y_ref, is_train=False, is_elim=False)

        rec_loss_ref = (X_ref.numpy() - decoded_ref.cpu().detach().numpy()) ** 2
        rec_loss_ref[X_ref == 0] = 0

        total_rec_loss_ref = np.sum(np.mean(rec_loss_ref, axis=1), axis=1)

        unique_numbers_ref = np.unique(y_mmsi_ref)

        recon_mmsi_ref = [
            np.mean(total_rec_loss_ref[y_mmsi_ref == mmsi]) for mmsi in unique_numbers_ref
        ]

        n_ref = len(recon_mmsi_ref)
        # Option 1: Sturges' formula
        sturges_bins_ref = int(np.ceil(np.log2(n_ref) + 1))

        # Option 2: Freedman-Diaconis rule
        iqr = np.subtract(*np.percentile(recon_mmsi_ref, [75, 25]))
        bin_width = 2 * iqr / np.cbrt(n_ref)
        freedman_bins_ref = int(
            np.ceil((np.max(recon_mmsi_ref) - np.min(recon_mmsi_ref)) / bin_width)
        )

        # Choose the number of bins based on the method you prefer (use min to prevent too many bins)
        num_bins_ref = max(1, min(sturges_bins_ref, freedman_bins_ref))

        plt.hist(
            recon_mmsi_ref,
            bins=num_bins_ref,
            color="gray",
            density=True,
            edgecolor="black",
            alpha=0.5,
            label="Reference Distribution",
        )

    conf_matrix = confusion_matrix(true_labels, predicted_labels)
    ConfusionMatrixDisplay(conf_matrix)
    tn, fp, fn, tp = conf_matrix.ravel()  # Extract values from confusion matrix

    ylim = plt.ylim()
    xlim = plt.xlim()

    # Dynamically position the confusion matrix values
    x_pos = (
        threshold + (xlim[1] - xlim[0]) * 0.02
    )  # Offset slightly to the right of the threshold line
    y_pos = ylim[1] * 0.85  # Position near the top of the histogram

    # Dynamically set the rectangle size based on the axis limits
    square_width = (xlim[1] - xlim[0]) * 0.12
    square_height = (ylim[1] - ylim[0]) * 0.15

    # Create a rectangle behind the text for the confusion matrix
    rectangle = patches.FancyBboxPatch(
        (
            (x_pos - square_width / 2) * 1.15,
            y_pos - square_height / 2,
        ),  # Center the rectangle on x_pos, y_pos
        square_width,
        square_height,
        boxstyle="round,pad=0.05",
        linewidth=1,
        edgecolor="black",
        facecolor="white",
        zorder=1,
    )

    # Add the rectangle to the plot
    plt.gca().add_patch(rectangle)

    # Annotate the confusion matrix in a 2x2 layout
    # Add dynamic text positions relative to the rectangle
    text_spacing = square_height * 0.25
    plt.text(
        x_pos * 1.125 - square_width * 0.25,
        y_pos + text_spacing,
        f"TN: {tn}",
        fontsize=12,
        color="navy",
        ha="center",
    )
    plt.text(
        x_pos * 1.125 + square_width * 0.25,
        y_pos + text_spacing,
        f"FP: {fp}",
        fontsize=12,
        color="darkred",
        ha="center",
    )
    plt.text(
        x_pos * 1.125 - square_width * 0.25,
        y_pos - text_spacing,
        f"FN: {fn}",
        fontsize=12,
        color="darkorange",
        ha="center",
    )
    plt.text(
        x_pos * 1.125 + square_width * 0.25,
        y_pos - text_spacing,
        f"TP: {tp}",
        fontsize=12,
        color="darkgreen",
        ha="center",
    )
    plt.text(
        x_pos * 1.125,
        y_pos + text_spacing * 1.26 * 2.5,
        f"Recall: {recall:.2f}",
        fontsize=12,
        color="black",
        ha="center",
    )
    plt.text(
        x_pos * 1.125,
        y_pos + text_spacing * 2.5,
        f"Precision: {precision:.2f}",
        fontsize=12,
        color="black",
        ha="center",
    )

    # plt.legend(handles=custom_legend, loc="upper right")
    plt.legend(title="Ranked by reconstruction loss", fontsize=12, title_fontsize=12)
    exstra_str = f"by Top {top_points} Points pr. Route" if top_points else "by Route"
    plt.xlabel(f"Reconstruction Loss {exstra_str}", fontsize=14)
    plt.ylabel("Number of obs. in bin", fontsize=14)
    plt.title(f"Timeframe: {timeframe[0].split('T')[0]} - {timeframe[1].split('T')[0]}")

    if save_path is not None:
        plt.savefig(os.path.join(save_path, f"{fig_name}.jpg"), bbox_inches="tight")
        plt.savefig(os.path.join(save_path, f"{fig_name}.pdf"), bbox_inches="tight")

    plt.show()

    return ship_routes_pos, ship_routes_false_neg


def plot_recon_mean_dist(
    X_data: torch.Tensor,
    y: torch.Tensor,
    y_mmsi: np.ndarray,
    X_ref: torch.Tensor,
    y_ref: torch.Tensor,
    y_mmsi_ref: np.ndarray,
    model: torch.nn.Module,
    ships_of_interest: Dict[int, Dict[str, str]],
    timeframe: List[float],
    df_ships: pd.DataFrame,
    top_amount: int = 3,
    save_path: Optional[str] = None,
) -> Dict[str, List[int]]:
    """
    This function has not been tested or updated in a while.

    Plot the reconstruction distribution of ships based on their reconstruction errors.

    Parameters:
        X_data (torch.tensor): Input data tensor.
        y (torch.tensor): Target data tensor.
        y_mmsi (np.array): Array of MMSI numbers.
        X_ref (torch.tensor): Reference input data tensor.
        y_ref (torch.tensor): Reference target data tensor.
        y_mmsi_ref (np.array): Array of MMSI numbers for reference data.
        model (torch.nn.Module): Neural network model.
        ships_of_interest (dict): Dictionary of MMSI numbers of ships of interest.
        timeframe (list): List containing the timeframe for the data.
        df_ships (pd.DataFrame): DataFrame containing ship information.
        top_amount (int, optional): Number of top reconstructed ships to display. Defaults to 3.
        save_path (None or Path, optional): Path to save the plot. Defaults to None.

    Returns:
        dict: Dictionary containing MMSI numbers of top reconstructed ships.
    """
    _, decoded, _, _, _, _, _, _ = model(X_data, y, is_train=False, is_elim=False)

    rec_loss = (X_data.numpy() - decoded.cpu().detach().numpy()) ** 2

    # Masking padded values
    rec_loss[X_data == 0] = 0

    total_rec_loss = np.sum(np.mean(rec_loss, axis=1), axis=1)

    unique_numbers = np.unique(y_mmsi)
    recon_mmsi = [np.mean(total_rec_loss[y_mmsi == mmsi]) for mmsi in unique_numbers]

    styles_ships_of_interest = {
        273418680: {"color": "firebrick", "marker": "o"},  # melkart
        273550600: {"color": "navy", "marker": "v"},  # yagry
        277558000: {"color": "peru", "marker": "P"},  # LOKYS
    }

    marker_styles = ["p", "s", "*", "h", "D"]  # Pentagon  # Square  # Star  # Hexagon  # Diamond

    colors = ["darkmagenta", "darkgreen", "slategray", "darkred", "steelblue"]

    s = 50
    lwidth = 0.75

    plt.figure(figsize=(16, 8))

    # Determine the number of bins dynamically using Sturges' formula or Freedman-Diaconis rule
    n = len(recon_mmsi)

    # Option 1: Sturges' formula
    sturges_bins = int(np.ceil(np.log2(n) + 1))

    # Option 2: Freedman-Diaconis rule
    iqr = np.subtract(*np.percentile(recon_mmsi, [75, 25]))
    bin_width = 2 * iqr / np.cbrt(n)
    freedman_bins = int(np.ceil((np.max(recon_mmsi) - np.min(recon_mmsi)) / bin_width))

    # Choose the number of bins based on the method you prefer (use min to prevent too many bins)
    num_bins = max(1, min(sturges_bins, freedman_bins))

    hist_values, bin_edges, _ = plt.hist(
        recon_mmsi,
        bins=num_bins,
        color="cornflowerblue",
        density=True,
        alpha=0.9,
        label=f"Histogram of {len(recon_mmsi)} vessels",
        zorder=0,
        edgecolor="black",
    )

    # Calculate bin centers for interpolation
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    ships_of_interest_counter = 0

    # sort_recon = np.sort(recon_mmsi)[::-1]
    sort_indices = np.argsort(recon_mmsi)[::-1]
    # sort_mmsi = y_mmsi[sort_indices]

    top_indices = np.argsort(recon_mmsi)[-top_amount:][::-1]

    mmsi_top = unique_numbers[top_indices]

    top_recon_dict = {}

    print(f"Top {top_amount} worst ronstructed ships are:")
    for i, (ID, mmsi) in enumerate(zip(top_indices, mmsi_top)):
        if mmsi in ships_of_interest.keys():
            color = styles_ships_of_interest[mmsi]["color"]
            marker = styles_ships_of_interest[mmsi]["marker"]
        else:
            color = colors[ships_of_interest_counter]
            marker = marker_styles[ships_of_interest_counter]
            ships_of_interest_counter += 1

        x = recon_mmsi[ID]  # X-coordinate of the vertical line

        name = df_ships["Ship Name"][df_ships["mmsi"] == mmsi].values[0]

        print(f"Name: {name} with mmsi: {mmsi}. Reconstruction error: {x:.3}")

        top_recon_dict[mmsi] = x

        # Compute the y-value using the KDE function at the marker_x position
        marker_y = np.interp(x, bin_centers, hist_values)
        plt.plot([x, x], [0, marker_y], linestyle="--", color="black", linewidth=lwidth, zorder=1)
        plt.scatter(x, marker_y, c=color, marker=marker, s=s, label=f"{i+1}: {name}", zorder=2)

    for ship, name in ships_of_interest.items():
        ID = np.where(unique_numbers == ship)[0]

        if len(np.where(unique_numbers == ship)[0]) != 0 and ship not in mmsi_top:
            ID = ID[0]
            color = styles_ships_of_interest[ship]["color"]
            marker = styles_ships_of_interest[ship]["marker"]

            # Create a custom vertical dashed line
            x = recon_mmsi[ID]  # X-coordinate of the vertical line

            placement = np.where(sort_indices == ID)[0][0]

            # Compute the y-value using the KDE function at the marker_x position
            marker_y = np.interp(x, bin_centers, hist_values)
            plt.plot(
                [x, x], [0, marker_y], linestyle="--", color="black", linewidth=lwidth, zorder=1
            )
            plt.scatter(
                x, marker_y, c=color, marker=marker, s=s, label=f"{placement+1}: {name}", zorder=2
            )

    if X_ref is not None:
        _, decoded_ref, _, _, _, _, _, _ = model(X_ref, y_ref, is_train=False, is_elim=False)

        rec_loss_ref = (X_ref.numpy() - decoded_ref.cpu().detach().numpy()) ** 2
        rec_loss_ref[X_ref == 0] = 0

        total_rec_loss_ref = np.sum(np.mean(rec_loss_ref, axis=1), axis=1)

        unique_numbers_ref = np.unique(y_mmsi_ref)

        recon_mmsi_ref = [
            np.mean(total_rec_loss_ref[y_mmsi_ref == mmsi]) for mmsi in unique_numbers_ref
        ]

        n_ref = len(recon_mmsi_ref)
        # Option 1: Sturges' formula
        sturges_bins_ref = int(np.ceil(np.log2(n_ref) + 1))

        # Option 2: Freedman-Diaconis rule
        iqr = np.subtract(*np.percentile(recon_mmsi_ref, [75, 25]))
        bin_width = 2 * iqr / np.cbrt(n_ref)
        freedman_bins_ref = int(
            np.ceil((np.max(recon_mmsi_ref) - np.min(recon_mmsi_ref)) / bin_width)
        )

        # Choose the number of bins based on the method you prefer (use min to prevent too many bins)
        num_bins_ref = max(1, min(sturges_bins_ref, freedman_bins_ref))

        plt.hist(
            recon_mmsi_ref,
            bins=num_bins_ref,
            color="gray",
            density=True,
            edgecolor="black",
            alpha=0.5,
            label="Reference Distribution",
        )

        top_indices_ref = np.argsort(recon_mmsi_ref)[-top_amount:][::-1]

        mmsi_top_ref = unique_numbers_ref[top_indices_ref]

        print(f"Top {top_amount} worst ronstructed ships in train are:")
        for i, (ID, mmsi) in enumerate(zip(top_indices_ref, mmsi_top_ref)):
            x = recon_mmsi_ref[ID]  # X-coordinate of the vertical line

            name = df_ships["Ship Name"][df_ships["mmsi"] == mmsi].values[0]

            print(f"Name: {name} with mmsi: {mmsi}. Reconstruction error: {x:.3}")

    plt.xlabel("Reconstruction Loss")
    plt.title(f"Timeframe: {timeframe[0]} - {timeframe[1]}")
    plt.legend()
    plt.show()

    if save_path is not None:
        plt.savefig(save_path / f"recon_dist{timeframe[0]}_{timeframe[1]}.jpg")
        plt.savefig(save_path / f"recon_dist{timeframe[0]}_{timeframe[1]}.pdf")

    return top_recon_dict


def plot_single_ship_route(
    ax: plt.Axes,
    longitudes: np.ndarray,
    latitudes: np.ndarray,
    y_time_test_ship: np.ndarray,
    mmsi: int,
    df_ships: pd.DataFrame,
    global_times: Optional[Tuple[float, float]] = None,
    reconstructed: bool = False,
) -> None:
    """
    Plot the route of a single ship on a map with a color gradient representing time progression.

    Parameters:
    ax : matplotlib.axes.Axes
        The axes object on which to plot the ship's route.
    longitudes : np.array
        Array of longitude coordinates for the ship's route.
    latitudes : np.array
        Array of latitude coordinates for the ship's route.
    y_time_test_ship : np.array
        Array of time values corresponding to the ship's route.
    mmsi : int
        Unique identifier for the ship.
    df_ships : pd.DataFrame
        DataFrame containing information about ships, including their MMSI.
    global_times : Tuple[float, float], optional
        Tuple specifying the global time range for normalization.
    reconstructed : bool, default=False
        Flag indicating whether the route is reconstructed.

    Returns:
    None
    """
    # Extract ship information from the DataFrame
    instance = df_ships[df_ships["mmsi"] == mmsi]
    ship_name = instance["Ship Name"].values[0]
    ship_type = instance["General Type"].values[0]
    # specific_ship_type = instance["Specific Type"].values[0]

    # Choose non zero-padded points for plotting
    valid_indices = [
        i
        for i, (lon, lat) in enumerate(zip(longitudes, latitudes))
        if not (np.isnan(lon) and np.isnan(lat))
    ]
    num_valid_points = len(valid_indices)

    # Transform to EPSG:3857
    # Create a GeoDataFrame for the original data points
    gdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy(longitudes, latitudes), crs="EPSG:4326")

    # Reproject to EPSG:3857 for compatibility with basemap
    gdf = gdf.to_crs(epsg=3857)

    # Plot the original path
    # Filter non-empty points
    points = [gdf.geometry[i] for i in valid_indices if not gdf.geometry[i].is_empty]

    # Generate the coordinates as a list of tuples for each segment
    coords = [(point.x, point.y) for point in points]
    segments = [coords[i : i + 2] for i in range(len(coords) - 1)]

    # Create time values for valid points
    if len(y_time_test_ship.shape) > 1:
        start_time, end_time = y_time_test_ship[0, 0], y_time_test_ship[-1, -1]
    else:
        start_time, end_time = y_time_test_ship[0], y_time_test_ship[1]
    time_values = np.linspace(start_time, end_time, num_valid_points)

    # Normalize the time values for color mapping
    if global_times is not None:
        norm = mcolors.Normalize(vmin=global_times[0], vmax=global_times[1])
    else:
        norm = mcolors.Normalize(vmin=min(time_values), vmax=max(time_values))

    if not reconstructed:
        # Create a colormap for the gradient
        cmap = cm.get_cmap("viridis")
        colors = [cmap(norm(time)) for time in time_values]

        # Create the LineCollection with the gradient
        lc = LineCollection(
            segments,
            colors=colors,
            linewidth=4,
            label=f"Route of: {ship_name}\nGeneral Type: {ship_type}",
        )

        # Plotting
        ax.add_collection(lc)

        # Plot the starting and ending points with distinct colors and labels
        ax.plot(
            coords[0][0],
            coords[0][1],
            marker="o",
            color=colors[0],
            markersize=8,
            label="Start Point",
        )
        ax.plot(
            coords[-1][0],
            coords[-1][1],
            marker="X",
            color=colors[-1],
            markersize=8,
            label="End Point",
        )

        # Create a colorbar as a gradient legend
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])

        # Define tick positions for the colorbar based on the time values
        tick_positions = np.linspace(start_time, end_time, num=5)
        tick_labels = [
            datetime.fromtimestamp(ts).strftime("%y-%m-%d\n%H:%M") for ts in tick_positions
        ]
        cbar = plt.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.1, pad=0.04)
        cbar.set_label(f"Time {ship_name}")
        cbar.set_ticks(tick_positions)  # Set ticks on the colorbar
        cbar.set_ticklabels(tick_labels)  # Set the tick labels to formatted datetime strings

        # Create a custom legend handle for the gradient line
        line_handle = plt.Line2D(
            [0],
            [0],
            color="red",
            linewidth=1,
            label=f"Route of: {ship_name}\nGeneral Type: {ship_type}",
        )

        # Show legend for start and end markers and the gradient line
        ax.legend(handles=[line_handle])
    else:
        # Create the LineCollection with the gradient
        lc = LineCollection(
            segments,
            colors="orange",
            linewidth=4,
            label=f"Reconstruction of: {ship_name}",
        )
        ax.add_collection(lc)


def plot_single_ship_route_loss(
    ax: plt.Axes,
    longitudes: np.ndarray,
    latitudes: np.ndarray,
    loss: np.ndarray,
    mmsi: int,
    df_ships: pd.DataFrame,
    reconstructed: bool = False,
) -> None:
    """
    Plot the route of a single ship on a map with a color gradient representing the loss values.

    Parameters:
    - ax: Matplotlib Axes object for plotting.
    - longitudes: Array of longitude coordinates.
    - latitudes: Array of latitude coordinates.
    - loss: Array of loss values corresponding to each coordinate.
    - mmsi: Unique identifier for the ship.
    - df_ships: DataFrame containing ship information.
    - global_loss: Tuple of global loss range (optional).
    - reconstructed: Flag indicating whether the route is reconstructed (default is False).

    Returns:
    - None
    """
    # Extract ship information from the DataFrame
    instance = df_ships[df_ships["mmsi"] == mmsi]
    ship_name = instance["Ship Name"].values[0]
    ship_type = instance["General Type"].values[0]
    # specific_ship_type = instance["Specific Type"].values[0]

    # Choose non zero-padded points for plotting
    valid_indices = [
        i
        for i, (lon, lat) in enumerate(zip(longitudes, latitudes))
        if not (np.isnan(lon) and np.isnan(lat))
    ]

    # extract loss values for valid indices
    reconstruction_errors = loss[valid_indices]

    # Transform to EPSG:3857
    # Create a GeoDataFrame for the original data points
    gdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy(longitudes, latitudes), crs="EPSG:4326")

    # Reproject to EPSG:3857 for compatibility with basemap
    gdf = gdf.to_crs(epsg=3857)

    # Plot the original path
    # Filter non-empty points
    points = [gdf.geometry[i] for i in valid_indices if not gdf.geometry[i].is_empty]

    # Generate the coordinates as a list of tuples for each segment
    coords = [(point.x, point.y) for point in points]
    segments = [coords[i : i + 2] for i in range(len(coords) - 1)]

    # Create time values for valid points
    # Normalize the reconstruction errors
    norm = mcolors.Normalize(vmin=min(reconstruction_errors), vmax=max(reconstruction_errors))
    cmap = cm.get_cmap("winter")  # Choose a colormap

    # Map reconstruction errors to colors
    if not reconstructed:
        colors = [cmap(norm(error)) for error in reconstruction_errors]

        # Create the LineCollection with the gradient
        lc = LineCollection(
            segments,
            colors=colors,
            linewidth=4,
            label=f"Route of: {ship_name}\nGeneral Type: {ship_type}",
        )

        # Plotting
        ax.add_collection(lc)

        # Plot the starting and ending points with distinct colors and labels
        ax.plot(
            coords[0][0],
            coords[0][1],
            marker="o",
            color=colors[0],
            markersize=8,
            label="Start Point",
        )
        ax.plot(
            coords[-1][0],
            coords[-1][1],
            marker="X",
            color=colors[-1],
            markersize=8,
            label="End Point",
        )

        # Create a colorbar as a gradient legend
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])

        cbar = plt.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.1, pad=0.04)
        tick_positions = np.linspace(min(reconstruction_errors), max(reconstruction_errors), num=5)
        cbar.set_label(f"Time {ship_name}")
        cbar.set_ticks(tick_positions)  # Set ticks on the colorbar
        cbar.set_ticklabels(
            [f"{error:.2f}" for error in tick_positions]
        )  # Set the tick labels to formatted reconstruction errors

        # Create a custom legend handle for the gradient line
        line_handle = plt.Line2D(
            [0],
            [0],
            color="red",
            linewidth=1,
            label=f"Route of: {ship_name}\nGeneral Type: {ship_type}",
        )

        # Show legend for start and end markers and the gradient line
        ax.legend(handles=[line_handle])
    else:
        # Create the LineCollection with the gradient
        lc = LineCollection(
            segments,
            colors="orange",
            linewidth=4,
            label=f"Reconstruction of: {ship_name}",
        )
        ax.add_collection(lc)


def plot_single_ship_route_from_X(
    ax: plt.Axes,
    index: int,
    X_data: np.ndarray | torch.Tensor,
    y_time: np.ndarray,
    unstandardize: Optional[Tuple[float, float]] = None,
    legend_label: str = "Input trajectory",
) -> None:
    """
    Plots the route of a single ship on a given axis using its trajectory data.

    Parameters:
        ax: The matplotlib axis on which to plot the ship's route.
        index (int): Index of the ship's data to plot.
        X_data (np.array): Array containing the ship's trajectory data.
        y_time (Tuple[float, float]): Tuple containing the start and end times for the trajectory.
        y_mmsi (np.array): Array of MMSI numbers corresponding to the ships.
        df_ships (pd.DataFrame): DataFrame containing information about the ships.
        unstandardize (optional): Tuple for unstandardizing the trajectory data.
        legend_label (str): Label for the legend entry of the plotted trajectory.

    Returns:
        None
    """

    X_data = X_data[index]
    X_safe = X_data.clone().detach().numpy()

    mask = (X_safe[:, 0] == 0) & (X_safe[:, 1] == 0)  # mask for zero-padded points
    X_safe[mask] = np.nan
    if unstandardize is not None:
        X_safe = X_safe * unstandardize[1] + unstandardize[0]
    latitudes, longitudes = X_safe[:, 0], X_safe[:, 1]

    # Choose non zero-padded points for plotting
    valid_indices = [
        i
        for i, (lon, lat) in enumerate(zip(longitudes, latitudes))
        if not (np.isnan(lon) and np.isnan(lat))
    ]
    num_valid_points = len(valid_indices)

    # Transform to EPSG:3857
    # Create a GeoDataFrame for the original data points
    gdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy(longitudes, latitudes), crs="EPSG:4326")

    # Reproject to EPSG:3857 for compatibility with basemap
    gdf = gdf.to_crs(epsg=3857)

    # Plot the original path
    # Filter non-empty points
    points = [gdf.geometry[i] for i in valid_indices if not gdf.geometry[i].is_empty]

    # Generate the coordinates as a list of tuples for each segment
    coords = [(point.x, point.y) for point in points]
    segments = [coords[i : i + 2] for i in range(len(coords) - 1)]

    # Create time values for valid points
    start_time, end_time = y_time[index, 0], y_time[index, 1]
    time_values = np.linspace(start_time, end_time, num_valid_points)

    # Normalize the time values for color mapping
    norm = mcolors.Normalize(vmin=min(time_values), vmax=max(time_values))
    cmap = cm.get_cmap("viridis")
    colors = [cmap(norm(time)) for time in time_values]

    # Create the LineCollection with the gradient
    # lc = LineCollection(
    #     segments,
    #     colors=colors,
    #     linewidth=4,
    #     label=f"Route of: {ship_name}\nGeneral Type: {ship_type}\nSpecific Type: {specific_ship_type}",
    # )
    legend_color = colors if legend_label == "Input trajectory" else "orange"
    lc = LineCollection(
        segments,
        colors=legend_color,
        linewidth=4,
        label=legend_label,
    )

    # Plotting
    ax.add_collection(lc)
    # line_gdf = gpd.GeoDataFrame(geometry=[line], crs="EPSG:3857")
    # line_gdf.plot(ax=ax, color='black', linewidth=2, label=f'Original Data')

    # Plot the starting and ending points with distinct colors and labels
    # ax.plot(
    #     coords[0][0], coords[0][1], marker="o", color=colors[0], markersize=8, label="Start Point"
    # )
    # ax.plot(
    #     coords[-1][0], coords[-1][1], marker="X", color=colors[-1], markersize=8, label="End Point"
    # )

    # Create a colorbar as a gradient legend
    # sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    # sm.set_array([])

    # # Define tick positions for the colorbar based on the time values
    # tick_positions = np.linspace(start_time, end_time, num=5)
    # tick_labels = [datetime.fromtimestamp(ts).strftime("%y-%m-%d\n%H:%M") for ts in tick_positions]

    # cbar = plt.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.1, pad=0.04)
    # cbar.set_label(f"Time {ship_name}")
    # cbar.set_ticks(tick_positions)  # Set ticks on the colorbar
    # cbar.set_ticklabels(tick_labels)  # Set the tick labels to formatted datetime strings

    # Create a custom legend handle for the gradient line
    # line_handle = plt.Line2D(
    #     [0],
    #     [0],
    #     color="red",
    #     linewidth=1,
    #     label=f"Route of: {ship_name}\nGeneral Type: {ship_type}\nSpecific Type: {specific_ship_type}",
    # )
    # line_handle = plt.Line2D(
    #     [0],
    #     [0],
    #     color=legend_color,
    #     linewidth=1,
    #     label=legend_label,
    # )

    # Show legend for start and end markers and the gradient line
    # ax.legend(handles=[line_handle])
    # ax.legend()
    ax.legend(framealpha=0.75, facecolor="lightgrey", fontsize=35, loc="upper right")


def plot_mean_ship_route(
    ax: plt.Axes,
    X_train_type: np.ndarray,
    y_train_type: np.ndarray,
    ship_type: str,
    data_set_name: str,
) -> None:
    """
    This has not been updated or tested in a while.

    Plot the mean ship route for a specific ship type in a given dataset.

    Parameters:
    - ax: Axes object for plotting
    - X_train_type: Input data for the ship type
    - y_train_type: Observation numbers corresponding to the input data
    - ship_type: Type of ship for plotting
    - data_set_name: Name of the dataset

    Returns:
    - None
    """
    X_reshaped = X_train_type.reshape(7165, -1)

    # Create a DataFrame with X data and observation numbers
    df = pd.DataFrame(X_reshaped)
    df["obs_number"] = y_train_type

    # Group by the observation number and compute the mean for each group
    grouped_mean = df.groupby("obs_number").mean()

    # Convert back to the original 3D shape (number of groups, 361, 4)
    grouped_mean_array = grouped_mean.values.reshape(-1, 361, 4)

    latitude_X_train_type_mean = grouped_mean_array[:, :, 0]  # * x_std[0] + x_mean[0]
    longitude_X_train_type_mean = grouped_mean_array[:, :, 1]  # * x_std[1] + x_mean[1]

    # Create a GeoDataFrame for the original data points
    gdf = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(
            longitude_X_train_type_mean.flatten(), latitude_X_train_type_mean.flatten()
        ),
        crs="EPSG:4326",
    )

    # Reproject to EPSG:3857 for compatibility with basemap
    gdf = gdf.to_crs(epsg=3857)

    n_obs_x_train = latitude_X_train_type_mean.shape[0]
    for i in tqdm(range(n_obs_x_train)):
        # Create a line for each individual path (assuming each path is stored as a segment)
        points = [point for point in gdf.geometry[i::n_obs_x_train].tolist() if not point.is_empty]

        # Generate the coordinates as a list of tuples for each segment
        coords = [(point.x, point.y) for point in points]
        segments = [coords[i : i + 2] for i in range(len(coords) - 1)]

        # Create a color gradient for each segment
        norm = mcolors.Normalize(vmin=0, vmax=len(segments))
        cmap = cm.get_cmap("viridis")
        colors = [cmap(norm(i)) for i in range(len(segments))]

        if i == 0:
            lc = LineCollection(
                segments,
                colors=colors,
                alpha=0.01,
                linewidth=2,
                label=f"Mean of every {ship_type} ship in {data_set_name}",
            )
            # Create a custom legend handle for the gradient line
        else:
            lc = LineCollection(segments, colors=colors, alpha=0.01, linewidth=2)

        ax.plot(coords[0][0], coords[0][1], marker="o", color=colors[0], alpha=0.01, markersize=8)
        ax.plot(
            coords[-1][0], coords[-1][1], marker="o", color=colors[-1], alpha=0.01, markersize=8
        )
        ax.add_collection(lc)

    line_handle = plt.Line2D(
        [0],
        [0],
        color="red",
        alpha=1,
        linewidth=1,
        label=f"Mean of every {ship_type} ship in {data_set_name}",
    )
    # Show legend for start and end markers and the gradient line
    ax.legend(handles=[line_handle], loc="upper right")


def plot_greyed_pantypes(
    ax: plt.Axes,
    pantype_decoded: np.ndarray,
    extra_pantypes: List[int],
    marker_step: int = 15,
    marker_size: int = 75,
    linewidths: float = 1.3,
    alpha: float = 0.5,
    zorder: int = 90,
    arrow_step: int = 30,
    arrow_scale: float = 1,
    arrow_mut_scale: int = 20,
) -> Tuple[MarkerTuple, str]:
    """
    Plot extra (not‐selected) pantypes in grey, without trajectories.
    Returns a single legend‐handle + label for “Other pantypes.”
    """
    import geopandas as gpd
    import numpy as np
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    for proto_idx in extra_pantypes:
        lat = pantype_decoded[proto_idx, :, 0]
        lon = pantype_decoded[proto_idx, :, 1]
        cog = np.deg2rad(pantype_decoded[proto_idx, :-1, 3])
        gdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326").to_crs(
            epsg=3857
        )
        coords = np.array([pt.coords[0] for pt in gdf.geometry])
        segments = [coords[i : i + 2] for i in range(len(coords) - 1)]
        lc = LineCollection(
            segments, colors="lightgrey", linewidths=linewidths, alpha=alpha, zorder=zorder
        )
        ax.add_collection(lc)
        ax.scatter(
            gdf.geometry.x[::marker_step],
            gdf.geometry.y[::marker_step],
            c="lightgrey",
            marker="o",
            s=marker_size,
            edgecolors="k",
            linewidths=0.5,
            alpha=alpha,
            zorder=zorder - 1,
        )

        # grey COG arrows
        xs = gdf.geometry.x.values
        ys = gdf.geometry.y.values
        for x0, y0, ang in zip(xs[::arrow_step], ys[::arrow_step], cog[::arrow_step]):
            dx = np.sin(ang) * arrow_scale
            dy = np.cos(ang) * arrow_scale
            arr = FancyArrowPatch(
                (x0, y0),
                (x0 + dx, y0 + dy),
                arrowstyle="Simple,head_length=0.3,head_width=0.3,tail_width=0.2",
                mutation_scale=arrow_mut_scale,
                facecolor="lightgrey",
                edgecolor="k",
                lw=1,
                zorder=zorder + 1,
                alpha=alpha,
            )
            ax.add_patch(arr)

    grey_handle = MarkerTuple(
        [
            Line2D(
                [],
                [],
                marker="o",
                color="none",
                markerfacecolor="lightgrey",
                markeredgecolor="k",
                markersize=10,
            )
        ]
    )
    return grey_handle, "Other pantypes for fishing class"


def plot_ship_inference3(
    ax: plt.Axes,
    selected_pantypes: List[int],
    pantype_decoded: np.ndarray,
    category_mapping_back: Dict[int, str],
    arrow_scale: float,
    fig_save_path: Optional[str] = None,
    cmap: plt.cm = plt.cm.jet,
    marker_step: int = 15,
    linewidths: float = 1.3,
    marker_size: int = 75,
    alpha: float = 1,
    arrow_step: int = 45,
    arrow_mut_scale: int = 20,
    norm_range: Tuple[int, int] = (0, 10),
) -> None:
    """
    Plot ship inference based on selected pantypes only and add the class (category)
    of each pantype.
    """
    n_proto = pantype_decoded.shape[0]
    n_classes = len(category_mapping_back)
    # Assume equal number of pantypes per class.
    pantypes_per_class = n_proto // n_classes

    global_norm = plt.Normalize(vmin=norm_range[0], vmax=norm_range[1])
    # Use one color per class.
    map_col = ListedColormap(plt.cm.Set2.colors[1 : n_classes + 1])

    # Assign style based on global index.
    pantype_styles = {}
    markers = ["o", "v", "s", "^", "D"]
    for proto in selected_pantypes:
        class_index = proto // pantypes_per_class
        category = category_mapping_back.get(class_index, "Unknown")
        pantype_styles[proto] = {
            "marker": markers[proto % len(markers)],
            "color": map_col.colors[class_index],
            "arrow_style": "Fancy",
            "name": f"Pantype {proto+1} ({category})",
        }

    # Plot each selected pantype.
    for pantype_idx in selected_pantypes:
        style = pantype_styles[pantype_idx]
        # Create GeoDataFrame for coordinate processing.
        proto_lat = pantype_decoded[pantype_idx, :, 0]
        proto_lon = pantype_decoded[pantype_idx, :, 1]
        proto_gdf = gpd.GeoDataFrame(
            geometry=gpd.points_from_xy(proto_lon, proto_lat), crs="EPSG:4326"
        ).to_crs(epsg=3857)
        proto_line = LineString([pt.coords[0] for pt in proto_gdf.geometry])
        proto_coords = np.array(proto_line.coords)
        proto_segments = [proto_coords[j : j + 2] for j in range(len(proto_coords) - 1)]
        proto_sog = pantype_decoded[pantype_idx, :, 2]
        proto_color_vals = (proto_sog[:-1] + proto_sog[1:]) / 2

        proto_lc = LineCollection(
            proto_segments,
            linewidths=linewidths,
            cmap=cmap,
            norm=global_norm,
            linestyles="-",
            zorder=99,
            alpha=alpha,
        )
        proto_lc.set_array(proto_color_vals)
        ax.add_collection(proto_lc)

        # Scatter with a black outline.
        ax.scatter(
            proto_gdf.geometry.x.values[::marker_step],
            proto_gdf.geometry.y.values[::marker_step],
            c=style["color"],
            edgecolors="k",
            alpha=alpha,
            s=marker_size,
            marker=style["marker"],
            zorder=98,
        )

        # Plot COG arrows with black outline.
        proto_cog = np.deg2rad(pantype_decoded[pantype_idx, :-1, 3])
        proto_x = proto_gdf.geometry.x.values
        proto_y = proto_gdf.geometry.y.values
        for x0, y0, angle in zip(
            proto_x[::arrow_step], proto_y[::arrow_step], proto_cog[::arrow_step]
        ):
            dx = np.sin(angle) * arrow_scale
            dy = np.cos(angle) * arrow_scale
            arrow = FancyArrowPatch(
                (x0, y0),
                (x0 + dx, y0 + dy),
                arrowstyle=style["arrow_style"],
                mutation_scale=arrow_mut_scale,
                facecolor=style["color"],
                edgecolor="k",
                lw=1,
                zorder=100,
            )
            ax.add_patch(arrow)

    # Build legend handles.
    marker_handles = []
    marker_labels = []
    for pantype_idx in selected_pantypes:
        style = pantype_styles[pantype_idx]
        handle = MarkerTuple(
            [
                Line2D(
                    [],
                    [],
                    marker=style["marker"],
                    linestyle="None",
                    markerfacecolor=style["color"],
                    markeredgecolor="k",
                    markersize=10,
                )
            ]
        )
        marker_handles.append(handle)
        marker_labels.append(f"{style['name']}")

    # Single neutral arrow legend.
    legend_arrow_handle = FancyArrowPatch(
        (0, 0),
        (0.25, 0),
        arrowstyle="Fancy",
        mutation_scale=arrow_mut_scale,
        facecolor="k",
        edgecolor="k",
        lw=1,
    )
    combined_handles = marker_handles + [legend_arrow_handle]
    combined_labels = marker_labels + ["COG"]

    ax.legend(
        combined_handles,
        combined_labels,
        handler_map={MarkerTuple: HandlerTuple(ndivide=None), FancyArrowPatch: HandlerArrow()},
        ncol=1,
        framealpha=0.75,
        facecolor="lightgrey",
        fontsize=10,
        title_fontsize=12,
        loc="upper left",
    )


def get_proto_bounds(pantype_decoded, proto_idx, margin=0.1):
    """
    Compute tight bounds around the pantype's trajectory (in EPSG:3857)
    with a specified margin.
    """
    lats = pantype_decoded[proto_idx, :, 0]
    lons = pantype_decoded[proto_idx, :, 1]
    gdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lons, lats), crs="EPSG:4326").to_crs(
        epsg=3857
    )
    xs = gdf.geometry.x
    ys = gdf.geometry.y
    minx, maxx = xs.min(), xs.max()
    miny, maxy = ys.min(), ys.max()
    mx = (maxx - minx) * margin
    my = (maxy - miny) * margin
    return minx - mx, maxx + mx, miny - my, maxy + my


def plot_ablation_pantypes_grouped(
    root_path: str,
    pantype_index_to_plot: int,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    y_anomaly: np.ndarray,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    category_mapping_back: Dict[int, str],
    map_bounds: Dict[str, float],
    fig_save_path: str,
    top_points: Optional[int] = None,
    ablation_model_names: Optional[List[str]] = None,
) -> None:
    """
    Loads each ablation model, calculates its AUC, and plots a specified pantype (pantype)
    on a single grouped map. Each model is represented by a unique color.

    Args:
        root_path (str): The root directory of the project.
        pantype_index_to_plot (int): The index of the pantype to plot.
        X_test (torch.Tensor): The test data features for AUC calculation.
        y_test (torch.Tensor): The test data labels for AUC calculation.
        y_anomaly (np.ndarray): The ground truth anomaly labels for AUC calculation.
        x_mean (np.ndarray): Mean values for data denormalization.
        x_std (np.ndarray): Standard deviation values for data denormalization.
        category_mapping_back (dict): Mapping from class index to class label.
        map_bounds (dict): A dictionary with keys 'minx', 'maxx', 'miny', 'maxy' for the map extent.
        fig_save_path (str): The base directory where plots will be saved.
        top_points (int, optional): The number of highest error points to consider for the loss. Defaults to None.
    """
    # --- Setup paths and initial plot ---
    ablation_cfg_dir = os.path.join(root_path, "config", "ablation_configs")

    # Define the desired order of models
    if ablation_model_names is None:
        ordered_model_names = [
            "ablation_baseline_Svalbard",
            "best_model_Svalbard",
            "ablation_crs_ent_Svalbard",
            "ablation_recon_Svalbard",
            "ablation_kl_Svalbard",
            "ablation_vol_Svalbard",
            "ablation_proto_Svalbard",
            "ablation_L_fast_Svalbard",
            "ablation_L_land_Svalbard",
            "ablation_L_phys_Svalbard",
            "ablation_L_slow_Svalbard",
            "ablation_L_std_Svalbard",
            "ablation_orth_Svalbard",
        ]
        fig_str_add = ""
    else:
        ordered_model_names = ablation_model_names
        fig_str_add = f"_{len(ordered_model_names)}"

    model_configs_paths = []
    for name in ordered_model_names:
        if name == "best_model_Svalbard":
            model_configs_paths.append("../../config/Svalbard_model_config.json")
        else:
            model_configs_paths.append(os.path.join(ablation_cfg_dir, f"{name}.json"))

    fig, ax = plt.subplots(figsize=(20, 18))
    minx, maxx = map_bounds["minx"], map_bounds["maxx"]
    miny, maxy = map_bounds["miny"], map_bounds["maxy"]
    arrow_scale = ((maxx - minx) + (maxy - miny)) / 2 / 60  # Smaller arrows
    arrow_mut_scale = 20
    arrow_step = 45

    legend_handles = []
    if len(ordered_model_names) > 10:
        colors = plt.cm.tab20.colors
    else:
        colors = plt.cm.tab10.colors

    # Mapping from model name to LaTeX loss term
    loss_name_map = {
        "ablation_L_fast_Svalbard": r"$\mathcal{L}_{\mathrm{fast}}$",
        "ablation_L_land_Svalbard": r"$\mathcal{L}_{\mathrm{land}}$",
        "ablation_L_phys_Svalbard": r"$\mathcal{L}_{\mathrm{phys}}$",
        "ablation_L_slow_Svalbard": r"$\mathcal{L}_{\mathrm{slow}}$",
        "ablation_L_std_Svalbard": r"$\mathcal{L}_{\mathrm{std}}$",
        "ablation_crs_ent_Svalbard": r"$\mathcal{L}_{\mathrm{pred}}$",
        "ablation_kl_Svalbard": r"$\mathcal{L}_{\mathrm{KL}}$",
        "ablation_orth_Svalbard": r"$\mathcal{L}_{\mathrm{orth}}$",
        "ablation_proto_Svalbard": r"$\mathcal{L}_{\mathrm{pan}}$",
        "ablation_recon_Svalbard": r"$\mathcal{L}_{\mathrm{recon}}$",
        "ablation_vol_Svalbard": r"$\mathcal{L}_{\mathrm{vol}}$",
        "ablation_baseline_Svalbard": "SEAuAIS (baseline)",
        "best_model_Svalbard": "SEAuAIS (baseline OG)",
    }

    print(f"Generating grouped plot for pantype #{pantype_index_to_plot + 1}...")

    # --- Loop through each model ---
    for i, config_path in enumerate(model_configs_paths):
        model_name = os.path.splitext(os.path.basename(config_path))[0]
        if model_name == "Svalbard_model_config":
            model_name = "best_model_Svalbard"
        if model_name == "ablation_orth_Svalbard":
            continue

        # 1. Load model configuration and define parameters
        config_loader = ModelConfigLoader.from_json(config_path)
        model_config = config_loader.get_model_params(model_name)
        params = {
            "n_features": model_config["n_features"],
            "latent_dim": model_config["latent_dim"],
            "seq_len": model_config["seq_len"],
            "pred_len": model_config["pred_len"],
            "n_layers": model_config["n_layers"],
            "n_heads": model_config["n_heads"],
            "dim_feedforward": model_config["dim_feedforward"],
            "num_classes": model_config["num_classes"],
            "num_pantypes": model_config["num_pantypes"],
            "network_mode": model_config["network_mode"],
            "dropout_rate": model_config["dropout_rate"],
            "activation_function": model_config.get("activation_function", "relu"),
            "means": x_mean,
            "stds": x_std,
        }

        # 2. Load the model
        net = define_model(params)
        model_path = os.path.join(root_path, f"models/{model_name}/lowest_test_recon_model.pth")
        net.load_state_dict(
            torch.load(model_path, map_location=torch.device("cpu"), weights_only=True)
        )
        net.eval()

        # 3. Calculate AUC score
        with torch.no_grad():
            pred_len = model_config.get("pred_len", 0)
            slice_end = -pred_len if pred_len > 0 else None
            _, decoded, _, _, _, _, _, _, _ = net(
                X_test[:, :slice_end, :], y_test, is_train=False, is_elim=False
            )
            rec_loss = (X_test[:, :slice_end, :].numpy() - decoded.cpu().numpy()) ** 2
            rec_loss[X_test[:, :slice_end, :].numpy() == 0] = 0

            if top_points:
                combined_rec_loss = np.sum(rec_loss, axis=2)
                total_rec_loss = np.zeros(combined_rec_loss.shape[0])
                for j in range(combined_rec_loss.shape[0]):
                    nonzero_values = combined_rec_loss[j][combined_rec_loss[j] != 0]
                    if len(nonzero_values) > 0:
                        use_points = min(top_points, len(nonzero_values))
                        total_rec_loss[j] = np.mean(np.sort(nonzero_values)[-use_points:])
            else:
                summed_across_features = np.sum(rec_loss, axis=2)
                masked_rec_loss = np.ma.masked_equal(summed_across_features, 0)
                total_rec_loss = np.ma.mean(masked_rec_loss, axis=1).filled(0)

        auc = roc_auc_score(y_anomaly, total_rec_loss)
        print(f"  - {model_name:<25}: AUC = {auc:.4f}")

        # 4. Get and denormalize pantypes
        pantype_decoded = net.get_pantype_decoded().detach().numpy() * x_std + x_mean
        num_pantypes = pantype_decoded.shape[0]
        if pantype_index_to_plot >= num_pantypes:
            print(f"    - Skipping plot: Index {pantype_index_to_plot} out of bounds.")
            continue

        # 5. Plotting logic for the current model's pantype
        color = colors[i % len(colors)]

        proto_lat = pantype_decoded[pantype_index_to_plot, :, 0]
        proto_lon = pantype_decoded[pantype_index_to_plot, :, 1]
        valid_points = (proto_lat != 0) & (proto_lon != 0)
        if not np.any(valid_points):
            continue

        proto_gdf = gpd.GeoDataFrame(
            geometry=gpd.points_from_xy(proto_lon[valid_points], proto_lat[valid_points]),
            crs="EPSG:4326",
        ).to_crs(epsg=3857)

        proto_line = LineString([pt.coords[0] for pt in proto_gdf.geometry])
        proto_coords = np.array(proto_line.coords)
        proto_segments = [proto_coords[j : j + 2] for j in range(len(proto_coords) - 1)]
        baseline_zorder = 1 if model_name == "best_model_Svalbard" else 0
        ax.add_collection(
            LineCollection(
                proto_segments,
                linewidths=2.5,
                colors=color,
                zorder=99 + baseline_zorder,
                alpha=0.8,
            )
        )

        # Add arrows for COG
        proto_cog = np.deg2rad(pantype_decoded[pantype_index_to_plot, valid_points, 3])
        proto_x = proto_gdf.geometry.x.values
        proto_y = proto_gdf.geometry.y.values
        for x0, y0, angle in zip(
            proto_x[::arrow_step], proto_y[::arrow_step], proto_cog[:-1][::arrow_step]
        ):
            dx, dy = np.sin(angle) * arrow_scale, np.cos(angle) * arrow_scale
            arrow = FancyArrowPatch(
                (x0, y0),
                (x0 + dx, y0 + dy),
                arrowstyle="Fancy",
                mutation_scale=arrow_mut_scale,
                facecolor=color,
                edgecolor="k",
                lw=0.5,
                zorder=100,
            )
            ax.add_patch(arrow)

        # Add a legend handle for this model
        label_name = loss_name_map.get(model_name, model_name)
        if model_name == "ablation_baseline_Svalbard":
            label_str = f"{label_name} (AUC: {auc:.2f})"
        else:
            label_str = f"{label_name:<25} (AUC: {auc:.2f})"

        legend_handles.append(
            Line2D([], [], color=color, linestyle="-", linewidth=5, label=label_str)
        )

    # --- Finalize and show the plot ---
    ax.set_axis_off()
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik, zorder=-1)

    legend = ax.legend(
        handles=legend_handles,
        loc="upper right",
        framealpha=0.85,
        facecolor="lightgrey",
        fontsize=20,
        title="Removed Loss Term",
        title_fontsize=25,
    )
    legend.get_title().set_fontweight("bold")

    # Save the final figure
    save_dir = os.path.join(fig_save_path, "ablations_grouped")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(
        save_dir, f"Grouped_Pantype_{pantype_index_to_plot + 1}{fig_str_add}.pdf"
    )
    plt.savefig(save_path, bbox_inches="tight")

    plt.show()


def plot_ablation_vs_baseline_pantypes(
    root_path: str,
    ablation_model_name: str,
    pantype_indices: List[int],
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    y_anomaly: np.ndarray,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    map_bounds: Dict[str, float],
    fig_save_path: str,
    top_points: Optional[int] = None,
    cmap_name: str = "tab10",
    legend_title: str = "Ablation Model Comparison",
) -> None:

    loss_name_map = {
        "ablation_L_fast_Svalbard": r"$\mathcal{L}_{\mathrm{fast}}$",
        "ablation_L_land_Svalbard": r"$\mathcal{L}_{\mathrm{land}}$",
        "ablation_L_phys_Svalbard": r"$\mathcal{L}_{\mathrm{phys}}$",
        "ablation_L_slow_Svalbard": r"$\mathcal{L}_{\mathrm{slow}}$",
        "ablation_L_std_Svalbard": r"$\mathcal{L}_{\mathrm{std}}$",
        "ablation_crs_ent_Svalbard": r"$\mathcal{L}_{\mathrm{pred}}$",
        "ablation_kl_Svalbard": r"$\mathcal{L}_{\mathrm{KL}}$",
        "ablation_orth_Svalbard": r"$\mathcal{L}_{\mathrm{orth}}$",
        "ablation_proto_Svalbard": r"$\mathcal{L}_{\mathrm{pan}}$",
        "ablation_recon_Svalbard": r"$\mathcal{L}_{\mathrm{recon}}$",
        "ablation_vol_Svalbard": r"$\mathcal{L}_{\mathrm{vol}}$",
        "ablation_baseline_Svalbard": "SEAuAIS (baseline)",
        "best_model_Svalbard": "SEAuAIS (baseline OG)",
    }

    # load & eval a model, return decoded pantypes & AUC
    def load_proto_and_auc(name):
        cfg_path = root_path + (
            "config/Svalbard_model_config.json"
            if name.startswith("best_model")
            else f"config/ablation_configs/{name}.json"
        )
        cfg = ModelConfigLoader.from_json(cfg_path).get_model_params(name)
        params = {
            k: cfg[k]
            for k in [
                "n_features",
                "latent_dim",
                "seq_len",
                "pred_len",
                "n_layers",
                "n_heads",
                "dim_feedforward",
                "num_classes",
                "num_pantypes",
                "network_mode",
                "dropout_rate",
            ]
        }
        params.update(
            activation_function=cfg.get("activation_function", "relu"), means=x_mean, stds=x_std
        )
        net = define_model(params)
        net.load_state_dict(
            torch.load(
                f"{root_path}models/{name}/lowest_test_recon_model.pth",
                map_location="cpu",
                weights_only=True,
            )
        )
        net.eval()

        with torch.no_grad():
            sl = -cfg.get("pred_len", 0)
            inp = X_test if sl == 0 else X_test[:, :sl, :]
            _, decoded, *_ = net(inp, y_test, is_train=False, is_elim=False)
            rec = (inp.numpy() - decoded.cpu().numpy()) ** 2
            rec[inp.numpy() == 0] = 0
            if top_points:
                sums = rec.sum(-1)
                loss = np.array(
                    [
                        (
                            np.mean(np.sort(s[s > 0])[-min(top_points, len(s[s > 0])) :])
                            if np.any(s > 0)
                            else 0
                        )
                        for s in sums
                    ]
                )
            else:
                masked = np.ma.masked_equal(rec.sum(-1), 0)
                loss = np.ma.mean(masked, axis=1).filled(0)
            auc = roc_auc_score(y_anomaly, loss)

        proto = net.get_pantype_decoded().detach().numpy() * x_std + x_mean
        return proto, auc

    # load baseline + ablation
    proto_base, auc_base = load_proto_and_auc("best_model_Svalbard")
    proto_abl, auc_abl = load_proto_and_auc(ablation_model_name)

    label_base = loss_name_map["best_model_Svalbard"]
    label_abl = loss_name_map.get(ablation_model_name, ablation_model_name)

    fig, ax = plt.subplots(figsize=(14, 14))
    minx, maxx = map_bounds["minx"], map_bounds["maxx"]
    miny, maxy = map_bounds["miny"], map_bounds["maxy"]
    arrow_scale = ((maxx - minx) + (maxy - miny)) / 2 / 60
    arrow_step = 45
    cmap = plt.get_cmap(cmap_name)

    # dashed style as a dash tuple
    DASHED = (0, (1, 1))

    for i, idx in enumerate(pantype_indices):
        color = cmap(i / len(pantype_indices))
        for proto, ls, alpha in ((proto_base, "-", 1.0), (proto_abl, DASHED, 0.4)):
            lat, lon = proto[idx, :, 0], proto[idx, :, 1]
            mask = (lat != 0) & (lon != 0)
            if not mask.any():
                continue
            gdf = gpd.GeoDataFrame(
                geometry=gpd.points_from_xy(lon[mask], lat[mask]), crs="EPSG:4326"
            ).to_crs(epsg=3857)
            coords = np.array(LineString([p.coords[0] for p in gdf.geometry]).coords)
            segs = [coords[j : j + 2] for j in range(len(coords) - 1)]
            ax.add_collection(
                LineCollection(
                    segs, colors=[color], linestyles=ls, linewidths=2.5, alpha=alpha, zorder=10
                )
            )
            cog = np.deg2rad(proto[idx, mask, 3])
            xs, ys = gdf.geometry.x.values, gdf.geometry.y.values
            for x0, y0, a in zip(xs[::arrow_step], ys[::arrow_step], cog[:-1][::arrow_step]):
                ax.add_patch(
                    FancyArrowPatch(
                        (x0, y0),
                        (x0 + np.sin(a) * arrow_scale, y0 + np.cos(a) * arrow_scale),
                        arrowstyle="Fancy",
                        mutation_scale=20,
                        facecolor=color,
                        edgecolor="k",
                        lw=0.5,
                        alpha=alpha,
                        zorder=100,
                    )
                )

    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_axis_off()
    ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik, zorder=-1)

    # legend: only two entries, show opacity & dash
    handles = [
        Line2D(
            [],
            [],
            color="k",
            linestyle="-",
            alpha=1.0,
            linewidth=3,
            label=f"{label_base} (AUC {auc_base:.2f})",
        ),
        Line2D(
            [],
            [],
            color="k",
            linestyle="--",
            alpha=0.4,
            linewidth=3,
            label=f"{label_abl} (AUC {auc_abl:.2f})",
        ),
    ]
    ax.legend(
        handles=handles,
        title=legend_title,
        loc="upper right",
        framealpha=0.8,
        facecolor="white",
        fontsize=14,
        title_fontsize=16,
    )

    ablation_short = ablation_model_name
    if ablation_model_name.startswith("ablation_") and ablation_model_name.endswith("_Svalbard"):
        ablation_short = ablation_model_name[len("ablation_") : -len("_Svalbard")]

    os.makedirs(fig_save_path, exist_ok=True)
    plt.savefig(
        os.path.join(fig_save_path, f"Svalbard_{ablation_short}_v_baseline.pdf"),
        bbox_inches="tight",
        dpi=300,
    )
    plt.show()


def plot_multi_model_multi_pantype(
    root_path,
    model_names,  # List[str], e.g. ['ablation_vol_Svalbard', 'ablation_kl_Svalbard']
    pantype_indices,  # List[int], e.g. list(range(25))
    X_test,
    y_test,
    y_anomaly,
    x_mean,
    x_std,
    map_bounds,
    fig_save_path,
    top_points=None,
    legend_title="Model Comparison",
):
    """
    Plot multiple pantypes for multiple models, with distinct line styles and colors.
    """

    # --- Setup ---
    loss_name_map = {
        "ablation_L_fast_Svalbard": r"$\mathcal{L}_{\mathrm{fast}}$",
        "ablation_L_land_Svalbard": r"$\mathcal{L}_{\mathrm{land}}$",
        "ablation_L_phys_Svalbard": r"$\mathcal{L}_{\mathrm{phys}}$",
        "ablation_L_slow_Svalbard": r"$\mathcal{L}_{\mathrm{slow}}$",
        "ablation_L_std_Svalbard": r"$\mathcal{L}_{\mathrm{std}}$",
        "ablation_crs_ent_Svalbard": r"$\mathcal{L}_{\mathrm{pred}}$",
        "ablation_kl_Svalbard": r"$\mathcal{L}_{\mathrm{KL}}$",
        "ablation_orth_Svalbard": r"$\mathcal{L}_{\mathrm{orth}}$",
        "ablation_proto_Svalbard": r"$\mathcal{L}_{\mathrm{pan}}$",
        "ablation_recon_Svalbard": r"$\mathcal{L}_{\mathrm{recon}}$",
        "ablation_vol_Svalbard": r"$\mathcal{L}_{\mathrm{vol}}$",
        "ablation_baseline_Svalbard": "SEAuAIS (baseline)",
        "best_model_Svalbard": "SEAuAIS (baseline OG)",
    }
    line_styles = ["-", "--", ":"]
    assert len(model_names) <= 3, "Max 3 models supported for line style clarity."

    if len(pantype_indices) <= 10:
        pantype_cmap = plt.get_cmap("tab10")
    elif len(pantype_indices) <= 20:
        pantype_cmap = plt.get_cmap("tab20")
    else:
        pantype_cmap = plt.get_cmap("tab20b")

    minx, maxx = map_bounds["minx"], map_bounds["maxx"]
    miny, maxy = map_bounds["miny"], map_bounds["maxy"]
    arrow_scale = ((maxx - minx) + (maxy - miny)) / 2 / 60
    arrow_step = 70

    fig, ax = plt.subplots(figsize=(20, 18))

    # --- Model loader ---
    def load_proto_and_auc(name):
        cfg_path = root_path + (
            "config/Svalbard_model_config.json"
            if name.startswith("best_model")
            else f"config/ablation_configs/{name}.json"
        )
        cfg = ModelConfigLoader.from_json(cfg_path).get_model_params(name)
        params = {
            k: cfg[k]
            for k in [
                "n_features",
                "latent_dim",
                "seq_len",
                "pred_len",
                "n_layers",
                "n_heads",
                "dim_feedforward",
                "num_classes",
                "num_pantypes",
                "network_mode",
                "dropout_rate",
            ]
        }
        params.update(
            activation_function=cfg.get("activation_function", "relu"), means=x_mean, stds=x_std
        )
        net = define_model(params)
        net.load_state_dict(
            torch.load(
                f"{root_path}models/{name}/lowest_test_recon_model.pth",
                map_location="cpu",
                weights_only=True,
            )
        )
        net.eval()
        with torch.no_grad():
            sl = -cfg.get("pred_len", 0)
            inp = X_test if sl == 0 else X_test[:, :sl, :]
            _, decoded, *_ = net(inp, y_test, is_train=False, is_elim=False)
            rec = (inp.numpy() - decoded.cpu().numpy()) ** 2
            rec[inp.numpy() == 0] = 0
            if top_points:
                sums = rec.sum(-1)
                loss = np.array(
                    [
                        (
                            np.mean(np.sort(s[s > 0])[-min(top_points, len(s[s > 0])) :])
                            if np.any(s > 0)
                            else 0
                        )
                        for s in sums
                    ]
                )
            else:
                masked = np.ma.masked_equal(rec.sum(-1), 0)
                loss = np.ma.mean(masked, axis=1).filled(0)
            auc = roc_auc_score(y_anomaly, loss)
        proto = net.get_pantype_decoded().detach().numpy() * x_std + x_mean
        return proto, auc

    # --- Plotting ---
    legend_handles = []
    ablation_short = ""
    for m_idx, model_name in enumerate(model_names):
        proto, auc = load_proto_and_auc(model_name)
        ls = line_styles[m_idx]

        label = loss_name_map.get(model_name, model_name)
        for p_idx, pantype_idx in enumerate(pantype_indices):
            color = pantype_cmap(p_idx / len(pantype_indices))
            lat, lon = proto[pantype_idx, :, 0], proto[pantype_idx, :, 1]
            mask = (lat != 0) & (lon != 0)
            if not mask.any():
                continue
            gdf = gpd.GeoDataFrame(
                geometry=gpd.points_from_xy(lon[mask], lat[mask]), crs="EPSG:4326"
            ).to_crs(epsg=3857)
            coords = np.array(LineString([p.coords[0] for p in gdf.geometry]).coords)
            segs = [coords[j : j + 2] for j in range(len(coords) - 1)]
            ax.add_collection(
                LineCollection(segs, colors=[color], linestyles=ls, linewidths=2.5, zorder=10)
            )
            # COG arrows
            cog = np.deg2rad(proto[pantype_idx, mask, 3])
            xs, ys = gdf.geometry.x.values, gdf.geometry.y.values
            for x0, y0, a in zip(xs[::arrow_step], ys[::arrow_step], cog[:-1][::arrow_step]):
                ax.add_patch(
                    FancyArrowPatch(
                        (x0, y0),
                        (x0 + np.sin(a) * arrow_scale, y0 + np.cos(a) * arrow_scale),
                        arrowstyle="Fancy",
                        mutation_scale=20,
                        facecolor=color,
                        edgecolor="k",
                        lw=0.5,
                        alpha=0.8,
                        zorder=100,
                    )
                )
        # Add one legend handle per model (not per pantype)
        legend_handles.append(
            Line2D([], [], color="k", linestyle=ls, linewidth=3, label=f"{label} (AUC {auc:.2f})")
        )

        if model_name.startswith("ablation_") and model_name.endswith("_Svalbard"):
            ablation_short += model_name[len("ablation_") : -len("_Svalbard")] + "_"

    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_axis_off()
    ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik, zorder=-1)

    ax.legend(
        handles=legend_handles,
        title=legend_title,
        loc="upper right",
        framealpha=0.8,
        facecolor="white",
        fontsize=25,
        title_fontsize=25,
    )

    os.makedirs(fig_save_path, exist_ok=True)

    plt.savefig(
        os.path.join(fig_save_path, "ablations_multi", f"{ablation_short}multi_pantype.pdf"),
        bbox_inches="tight",
    )
    plt.show()


def plot_ship_inference_old(
    ax,
    selected_pantypes,
    pantype_decoded,
    arrow_scale,
    fig_save_path=None,
    cmap=plt.cm.jet,
    marker_step=15,
    linewidths=1.3,
    marker_size=75,
    alpha=1,
    arrow_step=45,
    arrow_mut_scale=20,
    norm_range=(0, 10),
):
    """
    Plot ship inference based on selected pantypes only.

    Parameters:
      selected_pantypes (list): Prototype indices.
      pantype_decoded (np.ndarray): Array shaped (n_proto, seq_len, features).
      arrow_scale (float): Scale for arrow length.
      cmap: Colormap for line segments.
      marker_step, linewidths, marker_size, alpha, arrow_step: Plotting parameters.
      arrow_mut_scale (int): Mutation scale for arrows.
      norm_range (tuple): (vmin, vmax) for colormap normalization.
    """

    global_norm = plt.Normalize(vmin=norm_range[0], vmax=norm_range[1])
    n = len(selected_pantypes)
    # Use a qualitative colormap for up to 8 classes, fallback to jet if more
    # Use tab20 colormap for more distinct colors
    orange_shades = [
        "orangered",  # Orange
        "gold",  # DarkOrange
        "darkorange",  # Lighter Orange
    ]
    colors = orange_shades[:n]

    markers = ["o", "v", "s", "^", "D", "P", "*", "X"]
    arrow_style = "Fancy"
    legend_arrow_style = "Fancy,head_length=0.3,head_width=0.3,tail_width=0.3"

    pantype_styles = {}
    for i, proto in enumerate(selected_pantypes):
        pantype_styles[proto] = {
            "marker": markers[i % len(markers)],
            "color": colors[i],
            "arrow_style": arrow_style,
            "legend_arrow_style": legend_arrow_style,
            "name": f"Pantype {proto+1}",
        }

    # Plot each pantype
    for pantype_idx in selected_pantypes:
        style = pantype_styles[pantype_idx]
        proto_lat = pantype_decoded[pantype_idx, :, 0]
        proto_lon = pantype_decoded[pantype_idx, :, 1]
        proto_gdf = gpd.GeoDataFrame(
            geometry=gpd.points_from_xy(proto_lon, proto_lat), crs="EPSG:4326"
        ).to_crs(epsg=3857)
        proto_line = LineString([pt.coords[0] for pt in proto_gdf.geometry])
        proto_coords = np.array(proto_line.coords)
        proto_segments = [proto_coords[j : j + 2] for j in range(len(proto_coords) - 1)]
        proto_sog = pantype_decoded[pantype_idx, :, 2]
        proto_color_vals = (proto_sog[:-1] + proto_sog[1:]) / 2

        proto_lc = LineCollection(
            proto_segments,
            linewidths=linewidths,
            cmap=cmap,
            norm=global_norm,
            linestyles="-",
            zorder=99,
            alpha=alpha,
        )
        proto_lc.set_array(proto_color_vals)
        ax.add_collection(proto_lc)

        # Scatter with black outline
        ax.scatter(
            proto_gdf.geometry.x.values[::marker_step],
            proto_gdf.geometry.y.values[::marker_step],
            c=[style["color"]],
            edgecolors="k",
            alpha=alpha,
            s=marker_size,
            marker=style["marker"],
            label=style["name"],
            zorder=98,
        )

        # Plot pantype COG arrows (all same style)
        proto_cog = np.deg2rad(pantype_decoded[pantype_idx, :-1, 3])
        proto_x = proto_gdf.geometry.x.values
        proto_y = proto_gdf.geometry.y.values
        for x0, y0, angle in zip(
            proto_x[::arrow_step], proto_y[::arrow_step], proto_cog[::arrow_step]
        ):
            dx = np.sin(angle) * arrow_scale
            dy = np.cos(angle) * arrow_scale
            arrow = FancyArrowPatch(
                (x0, y0),
                (x0 + dx, y0 + dy),
                arrowstyle=arrow_style,
                mutation_scale=arrow_mut_scale,
                facecolor=style["color"],
                edgecolor="k",
                lw=1,
                zorder=100,
            )
            ax.add_patch(arrow)

    # Legend handles for markers
    marker_handles = []
    marker_labels = []
    for pantype_idx in selected_pantypes:
        style = pantype_styles[pantype_idx]
        handle = Line2D(
            [],
            [],
            marker=style["marker"],
            linestyle="None",
            markerfacecolor=style["color"],
            markeredgecolor="k",
            markersize=10,
        )
        marker_handles.append(handle)
        marker_labels.append(style["name"])

    # Single neutral arrow legend
    legend_arrow_handle = FancyArrowPatch(
        (0, 0),
        (0.25, 0),
        arrowstyle=arrow_style,
        mutation_scale=arrow_mut_scale,
        facecolor="k",
        edgecolor="k",
        lw=1,
    )
    combined_handles = marker_handles + [legend_arrow_handle]
    combined_labels = marker_labels + ["COG"]

    ax.legend(
        combined_handles,
        combined_labels,
        handler_map={MarkerTuple: HandlerTuple(ndivide=None), FancyArrowPatch: HandlerArrow()},
        ncol=1,
        framealpha=0.75,
        facecolor="lightgrey",
        fontsize=20,
        title_fontsize=12,
        loc="upper left",
    )

    # Shared colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=global_norm)
    sm.set_array([])
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("bottom", size="3%", pad=0.05)
    cbar = plt.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("Speed Over Ground (Knots)", fontsize=20)
    cbar.ax.tick_params(labelsize=20)
