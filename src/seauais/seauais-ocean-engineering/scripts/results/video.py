"""Generates an animated visualization of ship trajectories with anomaly detection.

This script:
1. Loads configuration data and sets up paths for model and data.
2. Defines ships of interest and the area polygon for the analysis.
3. Loads and preprocesses the data.
4. Defines and loads the trained model.
5. Calculates reconstruction loss and other metrics.
6. Prepares data for plotting.
7. Sets up and runs an animation to visualize ship movements and anomalies.

Usage:
    Update the paths and configuration as needed, then run the script to generate
    and save the animation visualization.
"""

import datetime
import json
import os
import pickle

import contextily as ctx
import geopandas as gpd
import matplotlib.cm as cm
import matplotlib.colors as mcolors

# For plots
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.animation import FuncAnimation
from shapely.geometry import Point
from tqdm import tqdm

# Plot functions
from inference_utils.plot_helper import plot_cables

# Custom packages
from model_utils.config import ModelConfigLoader

# SEAuAIS model
from SEAuAIS.preproc import preproc_func
from SEAuAIS.SEAuAIS_model import define_model

path_config: str = "config/data_config.json"
model_config_path: str = "config/best_model_config.json"
fig_save_path: str = "reports/videos/"


def main() -> None:
    threshold = 2.31  # Threshold found in the ship inference notebook
    print("Threshold for anomaly detection: ", threshold)

    with open(path_config) as file:
        config_data = json.load(file)

    config_loader = ModelConfigLoader.from_json(model_config_path)

    model_names = config_loader.get_all_model_keys()

    model = None
    if len(model_names) == 1 and model is None:
        model = model_names[0]
        print(model)

    model_config = config_loader.get_model_params(model)
    data_path = "data/processed/Svalbard_Full/"  # model_config['data_path']
    model_path = "models/MODEL_port_filtered/"  # +os.sep#model_config['train_path'] + os.sep #+ season + os.sep

    interim_path = "data/interim/"

    SAVE_DATA = True

    # ships_of_interest = {273418680: "Melkart-5", 273550600: "Yagry"}

    polygon_wkt = config_data["polygon_area"]
    area_polygon = gpd.GeoSeries.from_wkt([polygon_wkt])
    area_polygon.crs = "EPSG:4326"

    area_polygon = area_polygon.to_crs(epsg=3857)

    minx, miny, maxx, maxy = area_polygon.total_bounds

    if model_config["period"]:
        str_year = f'y{model_config["from_year"]}' if model_config["from_year"] is not None else ""
        train_test_data_processed = os.path.join(
            interim_path,
            f'{config_data["sample_rate"]}_nfeat_{model_config["n_features"]}wim{model_config["window_in_months"]}_{[f"{x:.2f}" for x in model_config["ratio_before_after"]]}_{str_year}_{model_config["test_start_date_string"]}_{model_config["test_end_date_string"]}_train_test_data.pkl',
        )
        list_info_path = os.path.join(
            interim_path,
            f'{config_data["sample_rate"]}_nfeat_{model_config["n_features"]}wim{model_config["window_in_months"]}_{[f"{x:.2f}" for x in model_config["ratio_before_after"]]}_{str_year}_{model_config["test_start_date_string"]}_{model_config["test_end_date_string"]}_list_data_info.pkl',
        )
    else:
        pred_len_Str = "" if model_config["pred_len"] == 0 else f'{model_config["pred_len"]}_'
        train_test_data_processed = os.path.join(
            interim_path,
            f'{pred_len_Str}{config_data["sample_rate"]}_nfeat_{model_config["n_features"]}_train_test_data.pkl',
        )
        list_info_path = os.path.join(
            interim_path,
            f'{pred_len_Str}{config_data["sample_rate"]}_nfeat_{model_config["n_features"]}_list_data_info.pkl',
        )
    if not os.path.exists(train_test_data_processed) or True:
        print("Loading and transforming data...")

        # Preproc the data
        preproc_data, list_data_info = preproc_func(
            config_data["processed_path"],
            model_config,
            period=True,
            from_year=model_config["from_year"],
        )
        if SAVE_DATA:
            with open(train_test_data_processed, "wb") as f:
                pickle.dump(preproc_data, f)
            with open(list_info_path, "wb") as f:
                pickle.dump(list_data_info, f)
            print("Done!")
        else:
            print("Warning data will not be used for future use.")
    else:
        print("Using saved training and test data instead of reloading")
        with open(train_test_data_processed, "rb") as f:
            preproc_data = pickle.load(f)
        with open(list_info_path, "rb") as f:
            list_data_info = pickle.load(f)

    X_test, y_test = preproc_data["X_test"], preproc_data["y_test"]
    y_time_test, y_mmsi_test = preproc_data["y_time_test"], preproc_data["y_mmsi_test"]

    category_mapping = list_data_info[0]
    category_mapping = {str(k): v for k, v in category_mapping.items()}
    x_mean, x_std = list_data_info[1], list_data_info[2]
    df_ships = pd.read_json(f"{data_path}df_ships.json")

    # Model parameters
    params = {
        "n_features": model_config[
            "n_features"
        ],  # Number of features to use. 4 uses all i.e. lat,lon,speed,course
        "latent_dim": model_config["latent_dim"],  # Size of latent dim
        "seq_len": model_config["seq_len"],  # Length of sequence/input,
        "pred_len": model_config["pred_len"],  # Length of sequence/input,
        "n_layers": model_config["n_layers"],  # Transformer parameter
        "n_heads": model_config["n_heads"],  # Transformer parameter
        "dim_feedforward": model_config["dim_feedforward"],  # Transformer parameter
        "num_classes": model_config["num_classes"],  # Number of ship types
        "num_pantypes": model_config["num_pantypes"],  # Pantypes per class
        "network_mode": model_config["network_mode"],  # 'fc' / 'transformer'
        "dropout_rate": model_config["dropout_rate"],  # Dropout rate
        "activation_function": model_config["activation_function"],
    }
    ### --- Done --- ###
    # Loading the model
    net = define_model(params)
    print("Using model with lowest recon score")
    net.load_state_dict(
        torch.load(
            f"{model_path}lowest_test_recon_model.pth",
            map_location=torch.device("cpu"),
            weights_only=True,
        )
    )

    # Prepare the data for plotting
    data = []
    for i in range(X_test.shape[0]):
        start_time = y_time_test[i, 0]
        end_time = y_time_test[i, 1]

        # Filter out rows in X where NaN values are present
        non_nan_indices = (
            (X_test[i, :, 0] != 0)
            & (X_test[i, :, 1] != 0)
            & (X_test[i, :, 2] != 0)
            & (X_test[i, :, 3] != 0)
        )
        cleaned_X = X_test[
            i, non_nan_indices, :
        ].numpy()  # * x_std + x_mean  # Apply standardization

        # Create a time sequence that matches the cleaned X data
        seq_len = len(cleaned_X)
        time_sequence = np.linspace(
            start_time, end_time, seq_len
        )  # Creates a sequence of times based on the length of cleaned_X

        # Add each non-NaN observation as a row in the DataFrame
        for j in range(seq_len):
            data.append(
                {
                    "lat": cleaned_X[j, 0],
                    "lon": cleaned_X[j, 1],
                    "sog": cleaned_X[j, 2],
                    "cog": cleaned_X[j, 3],
                    "y": y_test[i],
                    "mmsi": y_mmsi_test[i],
                    "time": time_sequence[j],
                    "start_time": start_time,
                    "end_time": end_time,
                }
            )

    df = pd.DataFrame(data)
    # Convert DataFrame to GeoDataFrame
    geometry = [
        Point(lon * x_std[1] + x_mean[1], lat * x_std[0] + x_mean[0])
        for lon, lat in zip(df["lon"], df["lat"])
    ]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326").to_crs(epsg=3857)

    # Custom marker for ships of interest
    # ships_of_interest_markers = {
    #     273418680: "$M5$",
    #     273550600: "$Y$",
    # }

    # Define the feature categories
    feat_cat = {0: "Lat", 1: "Lon", 2: "SOG", 3: "COG"}

    # Set up the animation data
    mmsi_dict = {
        mmsi: {
            "X": np.zeros((model_config["seq_len"], model_config["n_features"])),
            "y": df[df["mmsi"] == mmsi]["y"].iloc[0],
        }
        for mmsi in df["mmsi"].unique()
    }

    fig, ax = plt.subplots(figsize=(14, 20))

    cmap_green = cm.get_cmap("Greens")
    my_cmap_green = cmap_green(np.arange(cmap_green.N))

    # Set alpha
    my_cmap_green[:, -1] = np.linspace(0.1, 1, cmap_green.N)

    # Create new colormap
    my_cmap_green = mcolors.ListedColormap(my_cmap_green)

    # Create a colormap for the line
    cmap_red = cm.get_cmap("Reds")
    my_cmap_red = cmap_red(np.arange(cmap_red.N))

    # Set alpha
    my_cmap_red[:, -1] = np.linspace(0.1, 1, cmap_red.N)

    # Create new colormap
    my_cmap_red = mcolors.ListedColormap(my_cmap_red)

    norm = mcolors.Normalize(
        vmin=threshold, vmax=4 * threshold
    )  # Normalize the losses for coloring

    legend_sizes = np.linspace(40, 400, 4)
    errors_markers = [(size - 40) ** (1 / 3) for size in legend_sizes]
    legend_labels = [f": {error:.0f}" for error in errors_markers]

    colors = [my_cmap_red(norm(error)) for error in errors_markers]
    legend_entries = [
        ax.scatter([], [], color=color, s=size, edgecolor="black", label=label)
        for size, label, color in zip(legend_sizes, legend_labels, colors)
    ]

    # Add the legend to the plot
    size_legend = ax.legend(
        handles=legend_entries,
        title="Error Size",
        loc="lower center",
        ncol=len(legend_entries),
        bbox_to_anchor=(0.5, -0.06),
        borderpad=1.045,
        handletextpad=0.8,
        title_fontsize=12,
    )

    def _get_rec_loss(net, X, y, top_points=25):
        # X = X[y_mmsi == mmsi]
        # y = y[y_mmsi == mmsi]
        output, decoded, _, _, _, _, _, _, _ = net(X, y, is_train=False, is_elim=False)

        rec_loss = (X.numpy() - decoded.cpu().detach().numpy()) ** 2

        # Find the top 25 highest points for each feature
        top_losses = np.sort(rec_loss, axis=1)[:, -top_points:, :]
        mean_top_losses = np.mean(top_losses, axis=1)

        # Find the index of the feature with the highest mean loss
        highest_loss_feature = np.argmax(mean_top_losses, axis=1)

        losses = np.sum(rec_loss, axis=2)

        # Sort the 'losses' along axis 1 and get the top 25 largest values
        # sorted_losses = np.sort(losses, axis=1)

        # Initialize a mask with False (zeros), then set True for the indices of the top 25
        mask = np.zeros_like(losses, dtype=bool)

        # Loop through each row to set True for the top 25 largest values in that row
        for i, row in enumerate(losses):
            # Get the indices of the top 25 values in each row
            top_indices = np.argsort(row)[-25:]
            mask[i, top_indices] = True

        # Now, use the mask to set every other value to 0, keeping the top 25
        # modified_losses = np.where(mask, losses, 0)

        probabilities = torch.nn.functional.softmax(output, dim=1).detach().numpy()
        # Calculate predicted labels
        _, predicted = torch.max(output.data, 1)
        predicted = predicted.detach().numpy()
        # 3. Multiply the accuracy for category with the probability of prediction
        weighted_accuracies = []

        # Loop through each prediction and calculate the weighted accuracy
        for i, (true_label, pred_label) in enumerate(zip(y_test.numpy(), predicted)):
            prob = probabilities[i, pred_label]
            weighted_accuracies.append(prob * (true_label == pred_label))

        return losses, highest_loss_feature, predicted, np.array(weighted_accuracies)

    def _init():
        plt.tight_layout()
        fig.subplots_adjust(top=0.97)  # Adjust top to make space for the title
        # Set the bounds for the plot
        ax.set_xlim(minx, maxx)  # Set the bounds for the plot
        ax.set_ylim(miny, maxy)  # Set the bounds for the plot

        # Plot the cables
        plot_cables(ax)  # Plot the cables

        # Add the basemap
        ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik, zorder=-10)

        ax.set_axis_off()

        # Add the color bar
        sm = plt.cm.ScalarMappable(cmap=my_cmap_red, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.03, pad=0.06)
        cbar.set_label("Error")

    def _update_with_progress(frame, *args):
        result = _update(frame, *args)
        progress_bar.update(1)
        return result

    def _update(
        frame,
        update_rate=2 * 60,
        sample_rate=2 * 60,
        threshold=2.31,
        model=net,
        config=model_config,
        tail_length=12 * 60 * 60,
    ):
        # Clear previous lines
        for temp in ax.collections:
            temp.remove()
        while ax.artists:
            ax.artists.pop()

        current_time = frame
        # Get the data within the current window ie. new beween each frame
        window_data = gdf[
            (gdf["time"] <= current_time)
            & (gdf["time"] >= (current_time - (update_rate - sample_rate)))
        ]
        grouped = window_data.groupby("mmsi")

        # Initialize lists to store the final X and y arrays
        X_list = []
        y_list = []
        y_mmsi_list = []

        for mmsi, group in grouped:
            # Check if the group is not empty
            if len(group) > 0:
                X_step = np.zeros(
                    (len(group), config["n_features"])
                )  # Initialize an array to store the current group
                X_step[:, :] = group[
                    ["lat", "lon", "sog", "cog"]
                ].values  # Store the lat, lon, sog, and cog values in the array
                mmsi_dict[mmsi]["X"] = np.concatenate(
                    (mmsi_dict[mmsi]["X"][len(group) :, :], X_step), axis=0
                )  # Update the X array for the current MMSI

            # Check if X contains more than minimum length non-zero observations
            if (
                np.count_nonzero(mmsi_dict[mmsi]["X"])
                > config["min_length"] * config["n_features"]
            ):
                X_list.append(mmsi_dict[mmsi]["X"])
                y_list.append(mmsi_dict[mmsi]["y"])
                y_mmsi_list.append(mmsi)

        # Convert the lists to tensors for input to model
        X = torch.tensor(np.array(X_list)).float()
        y = torch.tensor(np.array(y_list))
        y_mmsi = np.array(y_mmsi_list)

        # Get the data within the x-hour trailing window (default 12 hours)
        tail_start_time = current_time - tail_length
        tail_data = gdf[(gdf["time"] > tail_start_time) & (gdf["time"] <= current_time)]

        valid_groups = tail_data.groupby("mmsi")

        sorted_y_mmsi = []
        if X.shape[0] > 0:
            losses_top_points, highest_loss_feature, pred, pred_prob = _get_rec_loss(
                model, X, y, top_points=int(X.shape[1] * 0.07)
            )

            mean_losses = (
                np.ma.masked_equal(losses_top_points[-15:], 0).mean(axis=1).filled(np.nan)
            )

            sorted_y_mmsi = y_mmsi[np.argsort(mean_losses)]

        sorted_valid_groups = []
        for mmsi in valid_groups.groups:
            if mmsi not in sorted_y_mmsi:
                sorted_valid_groups.append((mmsi, valid_groups.get_group(mmsi)))
        for mmsi in sorted_y_mmsi:
            if mmsi in valid_groups.groups:
                sorted_valid_groups.append((mmsi, valid_groups.get_group(mmsi)))

        artists_labels = []
        for mmsi, ship_data in sorted_valid_groups:
            # If there are observations for this ship within the 4-hour window
            if not ship_data.empty:
                # Create a line string for the tail of the ship
                feat_str = ""
                # Check if a sufficient amount of data has been processed for anomaly detection (20min) for the given ship
                if mmsi in y_mmsi:
                    loss = mean_losses[y_mmsi == mmsi][0]  # Get the mean loss for the current MMSI
                    losses_top_points_mmsi = losses_top_points[
                        (y_mmsi == mmsi), -len(ship_data["geometry"]) :
                    ][
                        0
                    ]  # Get the top loss points for the current MMSI

                    # Add a new column for the normalized errors
                    ship_data_plot = ship_data.copy()
                    # ship_data_plot.loc[:, "normalized_error"] = norm(losses_top_points_mmsi)
                    ship_data_plot.loc[:, "error"] = losses_top_points_mmsi

                    n_anomaly_points = np.sum(ship_data_plot["error"].tail(30) > threshold)
                    if n_anomaly_points < 10:
                        tail_data_4_hours = ship_data_plot[
                            (ship_data_plot["time"] > current_time - 4 * 60 * 60)
                            & (ship_data_plot["time"] <= current_time)
                        ]
                        if len(tail_data_4_hours["geometry"]) > 0:
                            n_anomaly_points_20min = np.sum(
                                tail_data_4_hours["error"].tail(10) > threshold
                            )

                            # # Sort the data by normalized error, this is to ensure larger errors are plotted on top
                            tail_data_4_hours = tail_data_4_hours.sort_values(by="error")

                            # Normalize the time values
                            norm_time = mcolors.Normalize(
                                vmin=tail_data_4_hours["time"].min(),
                                vmax=tail_data_4_hours["time"].max(),
                            )

                            colors = [
                                (
                                    my_cmap_red(norm(error))
                                    if error > threshold
                                    else cmap_green(norm_time(time))
                                )
                                for error, time in zip(
                                    tail_data_4_hours["error"], tail_data_4_hours["time"]
                                )
                            ]

                            marker_sizes = (
                                40 + tail_data_4_hours["error"] ** 3
                            )  # Base size of 50, increasing up to 200

                            # Define the size threshold
                            # size_threshold = 50  # Example threshold value

                            # # Get the markers based on the size
                            # markers = [
                            #     f"${df_ships['Ship Name'][df_ships['mmsi'] == mmsi].values[0][:2]}$" if size > size_threshold else 'o'
                            #     for size in marker_sizes
                            # ]

                            # Plot the data as scatter points with varying marker sizes and colors
                            # for x, y, size, color, marker in zip(tail_data_4_hours.geometry.x, tail_data_4_hours.geometry.y, marker_sizes, colors, markers):
                            #     ax.scatter(
                            #         x,
                            #         y,
                            #         s=size,
                            #         color=color,
                            #         linewidth=0.5,
                            #         marker=marker,
                            #     )
                            ax.scatter(
                                tail_data_4_hours.geometry.x,
                                tail_data_4_hours.geometry.y,
                                s=marker_sizes,
                                c=colors,
                                linewidth=0.5,
                            )
                            del ship_data_plot
                            color = "yellow" if n_anomaly_points_20min > 0 else "green"
                            # scatter = ax.scatter(
                            #     tail_data_4_hours.geometry.x,
                            #     tail_data_4_hours.geometry.y,
                            #     s=marker_sizes,
                            #     c=colors,
                            #     linewidth=0.5,
                            # )
                            # Creating strings for the legend
                            hours = (
                                (len(tail_data_4_hours["geometry"]) - 1) * 2 / 60
                            )  # Calculate the number of hours in the tail
                            feat_str = f" highest loss: {feat_cat[highest_loss_feature[y_mmsi == mmsi][0]]},"  # Add the highest loss feature to the label
                            del tail_data_4_hours

                    else:
                        ship_data_plot = ship_data_plot.sort_values(by="error")

                        # Normalize the time values
                        norm_time = mcolors.Normalize(
                            vmin=ship_data_plot["time"].min(), vmax=ship_data_plot["time"].max()
                        )

                        colors = [my_cmap_red(norm(error)) for error in ship_data_plot["error"]]

                        # Adjust marker size based on error intensity
                        marker_sizes = (
                            40 + ship_data_plot["error"] ** 3
                        )  # Base size of 50, increasing up to 200

                        # Define the size threshold
                        # size_threshold = 50  # Example threshold value

                        # Get the markers based on the size
                        # markers = [
                        #     f"${df_ships['Ship Name'][df_ships['mmsi'] == mmsi].values[0][:2]}$" if size > size_threshold else 'o'
                        #     for size in marker_sizes
                        # ]

                        # Plot the data as scatter points with varying marker sizes and colors
                        # for x, y, size, color, marker in zip(ship_data_plot.geometry.x, ship_data_plot.geometry.y, marker_sizes, colors, markers):
                        #     ax.scatter(
                        #         x,
                        #         y,
                        #         s=size,
                        #         color=color,
                        #         linewidth=0.5,
                        #         marker=marker,
                        #     )
                        color = "red"
                        ax.scatter(
                            ship_data_plot.geometry.x,
                            ship_data_plot.geometry.y,
                            s=marker_sizes,
                            c=colors,
                            linewidth=0.5,
                        )
                        # Creating strings for the legend
                        hours = (
                            (len(ship_data_plot["geometry"]) - 1) * 2 / 60
                        )  # Calculate the number of hours in the tail
                        feat_str = f" highest loss: {feat_cat[highest_loss_feature[y_mmsi == mmsi][0]]},"  # Add the highest loss feature to the label
                        del ship_data_plot

                else:
                    tail_data_4_hours = ship_data[
                        (ship_data["time"] > current_time - 4 * 60 * 60)
                        & (ship_data["time"] <= current_time)
                    ]
                    if len(tail_data_4_hours["geometry"]) > 0:
                        loss = 0

                        # Set the color for the marker in the legend
                        color = "green"

                        # Plotting the route for the given ship
                        # artist = tail_data_4_hours.plot(
                        #     ax=ax, column="time", cmap=my_cmap_green, linewidth=1
                        # )
                        hours = (
                            (len(tail_data_4_hours["geometry"]) - 1) * 2 / 60
                        )  # Calculate the number of hours in the tail
                        del tail_data_4_hours  # Free up memory

                        # Store the artist and label for sorting
                        # line_artists.extend(artist.get_children())

                # Add a marker at the front of the line
                name_str = ""
                # Check if the ship has been observed within the last 60 seconds (ie is currently in the area)
                if ship_data["time"].iloc[-1] >= (current_time - 119):
                    marker = f"${df_ships['Ship Name'][df_ships['mmsi'] == mmsi].values[0][:2]}$"  # Get the first two letters of the ship name
                    s = 400 + loss**4
                    ax.scatter(
                        ship_data.geometry.iloc[-1].x,
                        ship_data.geometry.iloc[-1].y,
                        color="orange",
                        edgecolor="black",
                        linewidth=0.8,  # Increase the edge width for visibility
                        s=s,
                        marker=marker,
                        zorder=100,
                    )
                    # line_artists.append(front_marker)

                    # Store the artist and label for sorting
                    loss_str = f" Loss: {loss:.2f}," if loss != 0 else ""
                    legend_entry = ax.scatter(
                        [],
                        [],
                        marker=marker,
                        color=color,
                        edgecolor="black",
                        linewidths=0.5,
                        s=400,  # +loss**2*50,
                        label=f"MMSI: {mmsi}{name_str},{feat_str}{loss_str} {hours:.2f}H",
                    )
                    artists_labels.append(
                        (
                            legend_entry,
                            f"MMSI: {mmsi}{name_str},{feat_str}{loss_str} {hours:.2f}H",
                            loss,
                        )
                    )

                # Add mplcursors for interactivity
                # cursor = mplcursors.cursor(front_marker, hover=True)
                # cursor.connect("add", lambda sel: sel.annotation.set_text(f"MMSI: {mmsi}\nTime: {ship_data['time'].iloc[-1]}"))

        # Sort the artists and labels by loss in descending order
        artists_labels.sort(key=lambda x: x[2], reverse=True)
        main_legend = ax.legend(
            *zip(*[(artist, label) for artist, label, loss in artists_labels]), loc="upper right"
        )
        ax.add_artist(main_legend)
        plt.title(
            datetime.datetime.fromtimestamp(current_time).strftime("%Y-%m-%d %H:%M:%S"),
            fontsize=20,
        )

        ax.add_artist(size_legend)
        # plt.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.1, pad=0.04)
        # plt.draw()
        # return line_artists

    update_rate = (
        2 * 60
    )  # Update frame rate in seconds (ie x amount of second passes for each frame)
    sample_rate = 2 * 60  # Sample rate in seconds
    cts = np.arange(y_time_test.min() + update_rate, y_time_test.max() + update_rate, update_rate)

    # line_artists = []

    # Create a tqdm progress bar
    progress_bar = tqdm(total=len(cts), desc="Animating", unit="frame")

    ani = FuncAnimation(
        fig,
        _update_with_progress,
        frames=cts,
        init_func=_init,
        interval=100,
        fargs=(update_rate, sample_rate, threshold, net, model_config),
        blit=False,
    )

    # Naming
    ani.save(os.path.join(fig_save_path, "animation_filtered.mp4"), writer="ffmpeg", fps=10)


if __name__ == "__main__":
    main()
