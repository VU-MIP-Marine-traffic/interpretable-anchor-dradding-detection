"""
utils/plotting.py
----------------
Utilities for visualizing AIS trajectories, heatmaps, and static map generation.
Provides functions to compute bin dimensions, map bounds, and render tracks.
"""

# Optionally set a non-interactive backend if desired
import os
import pickle
from math import ceil, cos, pi
from typing import *

import matplotlib
import matplotlib.gridspec as gridspec
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import progressbar
import requests
import seaborn as sns
import torch
from matplotlib.cm import hsv
from matplotlib.colors import ListedColormap
from sklearn.manifold import TSNE

# matplotlib.use("Agg")


def getDims(edges):
    """
    Calculate the number of bins for each feature from bin edges.
    Args:
        edges (tuple): Tuple of (lat_edges, lon_edges, speed_edges, course_edges)
    Returns:
        tuple: (lat_dim, lon_dim, speed_dim, course_dim)
    """
    lat_edges, lon_edges, speed_edges, course_edges = edges
    lat_dim = len(lat_edges) - 1
    lon_dim = len(lon_edges) - 1
    speed_dim = len(speed_edges) - 1
    course_dim = len(course_edges) - 1
    return lat_dim, lon_dim, speed_dim, course_dim


def findcenters(edges):
    """
    Find the center value of each bin for all features.
    Args:
        edges (tuple): Tuple of (lat_edges, lon_edges, speed_edges, course_edges)
    Returns:
        tuple: Lists of bin centers for each feature.
    """
    lat_edges, lon_edges, speed_edges, course_edges = edges
    lat_centers = [
        round((lat_edges[i] + lat_edges[i + 1]) / 2, 3) for i in range(len(lat_edges) - 1)
    ]
    lon_centers = [
        round((lon_edges[i] + lon_edges[i + 1]) / 2, 3) for i in range(len(lon_edges) - 1)
    ]
    speed_centers = [
        round((speed_edges[i] + speed_edges[i + 1]) / 2, 3) for i in range(len(speed_edges) - 1)
    ]
    course_centers = [
        round((course_edges[i] + course_edges[i + 1]) / 2, 3) for i in range(len(course_edges) - 1)
    ]
    return lat_centers, lon_centers, speed_centers, course_centers


def get_static_map_bounds(lat, lng, zoom, sx, sy):
    """
    Calculate the SW and NE boundaries of a static map given center and zoom.
    Args:
        lat (float): Latitude center
        lng (float): Longitude center
        zoom (int): Zoom level
        sx (int): Map width in pixels
        sy (int): Map height in pixels
    Returns:
        tuple: ((lat_min, lon_min), (lat_max, lon_max))
    """
    sz = 256 * 2**zoom
    res_lat = cos(lat * pi / 180.0) * 360.0 / sz
    res_lng = 360.0 / sz
    d_lat = res_lat * sy / 2
    d_lng = res_lng * sx / 2
    return ((lat - d_lat, lng - d_lng), (lat + d_lat, lng + d_lng))


def createStaticMap(edges, filename, zoom=8):
    # zoom defines the zoom level of the map. YOU MIGHT NEED TO MODIFY THIS DEPENDING ON THE ROI
    # edges = (LAT_EDGES, LON_EDGES, SOG_EDGES, COG_EDGES)
    # LAT_EDGES, LON_EDGES, ... are a list of bin edges obtained by np.arange(LAT_MIN, LAT_MAX+(LAT_RES/10000), LAT_RES) ect.
    # I use (config.LAT_EDGES, config.LON_EDGES, config.SOG_EDGES, config.COG_EDGES)

    lat_centers, lon_centers, speed_centers, course_centers = findcenters(edges)

    lat_center = lat_centers[int(len(lat_centers) / 2)]
    lon_center = lon_centers[int(len(lon_centers) / 2)]

    # Enter your api key here. Make a google cloud account and get a maps API. You might need to put in payment infomation but you get a free number of requests each month which should be enough
    api_key = "AIzaSyDlcykEvbuUgECkv3BvGH47u307Y9BPj3o"

    # url variable store url
    url = "https://maps.googleapis.com/maps/api/staticmap?"

    # center defines the center of the map,
    # equidistant from all edges of the map.
    center = (
        str(lat_center) + "," + str(lon_center)
    )  # {latitude,longitude} pair (e.g. "40.714728,-73.998672")

    url = (
        url
        + "center="
        + center
        + "&zoom="
        + str(zoom)
        + "&size=640x640&key="
        + api_key
        + "&sensor=false&maptype=terrain"
    )

    # get method of requests module
    # return response object
    r = requests.get(url)

    # wb mode is stand for write binary mode
    f = open("plots/" + filename + ".png", "wb")

    # r.content gives content,
    # in this case gives image
    f.write(r.content)

    # close method of file object
    # save and close the file
    f.close()


def getPositionalBoundaries(edges, zoom=8):
    """
    Compute latitude/longitude min/max boundaries based on bin edges and zoom.
    Args:
        edges (tuple): Bin edges for features.
        zoom (int): Static map zoom level.
    Returns:
        tuple: (lat_min, lat_max, lon_min, lon_max)
    """
    lat_centers, lon_centers, speed_centers, course_centers = findcenters(edges)

    lat_center = lat_centers[int(len(lat_centers) / 2)]
    lon_center = lon_centers[int(len(lon_centers) / 2)]

    SW_corner, NE_corner = get_static_map_bounds(lat_center, lon_center, zoom, 640, 640)
    lat_min, lon_min = SW_corner
    lat_max, lon_max = NE_corner

    return lat_min, lat_max, lon_min, lon_max


def forceAspect(ax, aspect=1):
    """
    Set equal aspect ratio on map axes based on image extent.
    Args:
        ax (matplotlib.axes.Axes): Axes with image loaded.
        aspect (float): Aspect ratio to enforce.
    """
    images = ax.get_images()
    if not images:
        return
    extent = images[0].get_extent()
    ratio = abs((extent[1] - extent[0]) / (extent[3] - extent[2]))
    ax.set_aspect(ratio / aspect)


def PlotTrack(
    encodedTrack,
    ax,
    edges=None,
    color=None,
    linestyle="solid",
    show_coords=False,
    insertSpeed=False,
    insertCourse=False,
):
    """
    Render an AIS track on provided axes, optionally colored by time or custom mask.
    Args:
        encodedTrack (np.ndarray): One-hot or direct feature array per timestep.
        ax (matplotlib.axes.Axes): Axes to plot on.
        edges (tuple, optional): Bin edges for one-hot decoding if needed.
        color (None, np.ndarray, or str): Colormap mask or fixed color.
        linestyle (str): Line style for track segments.
        show_coords (bool): If True, print coordinates arrays.
        insertSpeed (bool): If True, annotate plot with speed values.
        insertCourse (bool): If True, annotate plot with course values.
    """
    seq_len, data_dim = encodedTrack.shape
    # Decode or assign features
    if data_dim == 2:
        lat = encodedTrack[:, 0]
        lon = encodedTrack[:, 1]
        insertSpeed = False  # change insertspeed to false since speed is not provided.
    elif data_dim == 4:
        lat = encodedTrack[:, 0]
        lon = encodedTrack[:, 1]
        speed = encodedTrack[:, 2]
        course = encodedTrack[:, 3]
    else:
        lat_edges, lon_edges, speed_edges, course_edges = edges

        lat_dim = len(lat_edges) - 1
        lon_dim = len(lon_edges) - 1
        speed_dim = len(speed_edges) - 1
        course_dim = len(course_edges) - 1

        lat_centers = [
            round((lat_edges[i] + lat_edges[i + 1]) / 2, 3) for i in range(len(lat_edges) - 1)
        ]
        lon_centers = [
            round((lon_edges[i] + lon_edges[i + 1]) / 2, 3) for i in range(len(lon_edges) - 1)
        ]
        speed_centers = [
            round((speed_edges[i] + speed_edges[i + 1]) / 2, 3)
            for i in range(len(speed_edges) - 1)
        ]
        course_centers = [
            round((course_edges[i] + course_edges[i + 1]) / 2, 3)
            for i in range(len(course_edges) - 1)
        ]

        lat = np.zeros(seq_len)
        lon = np.zeros(seq_len)
        speed = np.zeros(seq_len)
        course = np.zeros(seq_len)

        for i in range(seq_len):
            lat[i] = lat_centers[np.argmax(encodedTrack[i, 0:lat_dim])]
            lon[i] = lon_centers[np.argmax(encodedTrack[i, lat_dim : (lat_dim + lon_dim)])]
            speed[i] = speed_centers[
                np.argmax(encodedTrack[i, (lat_dim + lon_dim) : (lat_dim + lon_dim + speed_dim)])
            ]
            course[i] = course_centers[
                np.argmax(
                    encodedTrack[
                        i,
                        (lat_dim + lon_dim + speed_dim) : (
                            lat_dim + lon_dim + speed_dim + course_dim
                        ),
                    ]
                )
            ]

    if show_coords:
        print(lat)
        print(lon)

    points = np.vstack([lon, lat]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    cmap = plt.get_cmap("inferno")  # Black is start, yellow is end
    if color is None:
        colors = [cmap(float(ii) / (seq_len - 1)) for ii in range(seq_len - 1)]
    elif isinstance(color, np.ndarray):
        colors = np.where(color, "red", "blue").tolist()
    else:
        colors = [color] * (seq_len - 1)

    for ii in range(2, seq_len - 1):
        segii = segments[ii]
        # Plot each segment with defined color and line style
        (lii,) = ax.plot(segii[:, 0], segii[:, 1], color=colors[ii], linestyle=linestyle)

        lii.set_solid_capstyle("round")

    if color is not None:
        ax.scatter(lon[0], lat[0], color="k")

    if insertSpeed and insertCourse:
        ins = ax.inset_axes([0.05, 0.8, 0.35, 0.2])
        ins.plot(speed)
        ins.set_ylabel("Speed", fontsize=10)
        ins.tick_params(axis="y", labelsize=10)
        ins.yaxis.tick_right()
        ins.get_xaxis().set_visible(False)
        ins = ax.inset_axes([0.05, 0.6, 0.35, 0.2])
        ins.plot(course)
        ins.set_ylabel("Course", fontsize=10)
        ins.tick_params(axis="both", labelsize=10)
        ins.yaxis.tick_right()
    elif insertSpeed:
        ins = ax.inset_axes([0.05, 0.6, 0.35, 0.4])
        ins.plot(speed)
        ins.set_ylabel("Speed", fontsize=12)
        ins.tick_params(axis="y", labelsize=12)
        ins.yaxis.tick_right()
    elif insertCourse:
        ins = ax.inset_axes([0.05, 0.6, 0.35, 0.4])
        ins.plot(course)
        ins.set_ylabel("Course", fontsize=12)
        ins.tick_params(axis="y", labelsize=12)
        ins.yaxis.tick_right()

    # ax.set_xlabel('longitude')
    # ax.set_ylabel('latitude')

    return ax


def plotDataset(dataset, ax, n=5000):
    """
    Plot a sample of tracks from a dataset on the given axes.
    Args:
        dataset: AISDataset providing track sequences.
        ax: matplotlib Axes to draw trajectories.
        n: Number of tracks to sample (defaults to 5000).
    Returns:
        matplotlib Axes with plotted tracks.
    """

    xlist = []
    ylist = []
    for i in progressbar.progressbar(range(0, n)):
        tmp = dataset[i]
        mmsi = tmp[0]
        track = tmp[6]
        lon, lat, _, _ = PlotDatasetTrack(track, dataset.params["binedges"])
        xlist.extend(lon)
        ylist.extend(lat)
        xlist.append(None)
        ylist.append(None)

    ax.plot(xlist, ylist, "gray")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")

    return ax


def PlotDatasetTrack(encodedTrack, edges):
    """
    Decode and return positional arrays from one-hot encoded track.
    Args:
        encodedTrack (np.ndarray): 2D array of one-hot encoded updates.
        edges (tuple): Bin edges used for decoding (lat, lon, speed, course).
    Returns:
        tuple: (lon, lat, speed, course) arrays of separate features.
    """

    seq_len, data_dim = encodedTrack.shape
    lat_edges, lon_edges, speed_edges, course_edges = edges

    lat_dim = len(lat_edges) - 1
    lon_dim = len(lon_edges) - 1
    speed_dim = len(speed_edges) - 1
    course_dim = len(course_edges) - 1

    lat_centers = [
        round((lat_edges[i] + lat_edges[i + 1]) / 2, 3) for i in range(len(lat_edges) - 1)
    ]
    lon_centers = [
        round((lon_edges[i] + lon_edges[i + 1]) / 2, 3) for i in range(len(lon_edges) - 1)
    ]
    speed_centers = [
        round((speed_edges[i] + speed_edges[i + 1]) / 2, 3) for i in range(len(speed_edges) - 1)
    ]
    course_centers = [
        round((course_edges[i] + course_edges[i + 1]) / 2, 3) for i in range(len(course_edges) - 1)
    ]

    lat = np.zeros(seq_len)
    lon = np.zeros(seq_len)
    speed = np.zeros(seq_len)
    course = np.zeros(seq_len)

    for i in range(seq_len):
        lat[i] = lat_centers[np.argmax(encodedTrack[i, 0:lat_dim])]
        lon[i] = lon_centers[np.argmax(encodedTrack[i, lat_dim : (lat_dim + lon_dim)])]
        speed[i] = speed_centers[
            np.argmax(encodedTrack[i, (lat_dim + lon_dim) : (lat_dim + lon_dim + speed_dim)])
        ]
        course[i] = course_centers[
            np.argmax(
                encodedTrack[
                    i,
                    (lat_dim + lon_dim + speed_dim) : (lat_dim + lon_dim + speed_dim + course_dim),
                ]
            )
        ]

    return lon, lat, speed, course


def plotRecon(dataset, idx, model, ax, print_=False):
    """
    Plot reconstruction comparison for a single track.
    Args:
        dataset: AISDataset instance with sequence data.
        idx: Index of the sample to reconstruct.
        model: Trained model with forward interface for predictions.
        ax: matplotlib Axes to plot on.
        print_: If True, print intermediate arrays for debugging.
    Returns:
        matplotlib Axes with plotted reconstruction and title.
    """
    _, _, labels, known_labels, length, inputs, targets = dataset[idx]
    datadim = inputs.shape[1]
    inputs = inputs.to(device)
    targets = targets.to(device)
    labels = labels.to(device)
    known_labels = known_labels.to(device)

    logits = torch.zeros(length.int().item(), 1, datadim, device=device)
    model.eval()
    _, _, _, _, pred_score, logits, _, _, _, _, _ = model(
        inputs.unsqueeze(0),
        targets.unsqueeze(0),
        labels.unsqueeze(0),
        known_labels.unsqueeze(0),
        logits=logits,
    )
    _, pred = torch.max(pred_score.data, 1)

    logits = logits.cpu()
    recon = plotting.logitToTrack(logits, dataset.params["binedges"])

    PlotTrack(recon, trainset.params["binedges"], ax, color=None, print_=print_)
    class_ = classnames[labels] if labels > -1 else "unknown"
    ax.set_title("True shiptype: " + class_ + ". Predicted shiptype: " + classnames[pred])

    return ax


def plotTrackUncertainty(dataset, idx, model, ax):
    """
    Plot upper and lower uncertainty bounds of model reconstruction.
    Args:
        dataset: AISDataset instance.
        idx: Sample index.
        model: Trained model supporting sample_method argument.
        ax: matplotlib Axes.
    Returns:
        matplotlib Axes with uncertainty overlays.
    """
    _, _, labels, known_labels, length, inputs, targets, _ = dataset[idx]
    datadim = inputs.shape[1]
    inputs = inputs.to(device)
    targets = targets.to(device)
    labels = labels.to(device)
    known_labels = known_labels.to(device)

    logits = torch.zeros(length.int().item(), 1, datadim, device=device)
    _, _, _, _, pred_score, logits, _, _, _, _, _ = model(
        inputs.unsqueeze(0),
        targets.unsqueeze(0),
        labels.unsqueeze(0),
        logits=logits,
        sample_method="mean",
    )
    pred_score, _ = pred_score
    _, pred = torch.max(pred_score.data, -1)

    logits = logits.cpu()
    recon = plotting.logitToTrack(logits, dataset.params["binedges"])

    print("mean")

    PlotTrack(recon, trainset.params["binedges"], ax, color=None, lsty="solid", print_=True)
    ax.set_title(
        "True shiptype: " + classnames[labels] + ". Predicted shiptype: " + classnames[pred]
    )

    # Upper
    logits = torch.zeros(length.int().item(), 1, datadim, device=device)
    _, _, _, _, _, logits, _, _, _, _, _ = model(
        inputs.unsqueeze(0),
        targets.unsqueeze(0),
        labels.unsqueeze(0),
        logits=logits,
        sample_method="upper",
    )

    logits = logits.cpu()
    recon = plotting.logitToTrack(logits, dataset.params["binedges"])

    print("upper")

    PlotTrack(recon, trainset.params["binedges"], ax, color=None, lsty="dashed", print_=True)

    # Lower
    logits = torch.zeros(length.int().item(), 1, datadim, device=device)
    _, _, _, _, _, logits, _, _, _, _, _ = model(
        inputs.unsqueeze(0),
        targets.unsqueeze(0),
        labels.unsqueeze(0),
        logits=logits,
        sample_method="lower",
    )

    logits = logits.cpu()
    recon = plotting.logitToTrack(logits, dataset.params["binedges"])

    print("lower")

    PlotTrack(recon, trainset.params["binedges"], ax, color=None, lsty="dashed", print_=True)

    return ax


def Plot4HotEncodedTrack(encodedTrack, edges, ax=None):
    """
    Plot a 4-hot encoded track in 3D space (lon, lat, speed) for visualization.
    Args:
        encodedTrack (np.ndarray): One-hot encoded updates shape (T, features).
        edges (tuple): Bin edges for decoding axes.
        ax (matplotlib Axes3D, optional): Axes on which to plot; created if None.
    Returns:
        matplotlib Axes3D with the 3D track.
    """

    seq_len, data_dim = encodedTrack.shape
    lat_edges, lon_edges, speed_edges, course_edges = edges

    lat_dim = len(lat_edges) - 1
    lon_dim = len(lon_edges) - 1
    speed_dim = len(speed_edges) - 1
    course_dim = len(course_edges) - 1

    lat_centers = [
        round((lat_edges[i] + lat_edges[i + 1]) / 2, 3) for i in range(len(lat_edges) - 1)
    ]
    lon_centers = [
        round((lon_edges[i] + lon_edges[i + 1]) / 2, 3) for i in range(len(lon_edges) - 1)
    ]
    speed_centers = [
        round((speed_edges[i] + speed_edges[i + 1]) / 2, 3) for i in range(len(speed_edges) - 1)
    ]
    course_centers = [
        round((course_edges[i] + course_edges[i + 1]) / 2, 3) for i in range(len(course_edges) - 1)
    ]

    lat = np.zeros(seq_len)
    lon = np.zeros(seq_len)
    speed = np.zeros(seq_len)
    course = np.zeros(seq_len)

    for i in range(seq_len):
        lat[i] = lat_centers[np.argmax(encodedTrack[i, 0:lat_dim])]
        lon[i] = lon_centers[np.argmax(encodedTrack[i, lat_dim : (lat_dim + lon_dim)])]
        speed[i] = speed_centers[
            np.argmax(encodedTrack[i, (lat_dim + lon_dim) : (lat_dim + lon_dim + speed_dim)])
        ]
        course[i] = course_centers[
            np.argmax(
                encodedTrack[
                    i,
                    (lat_dim + lon_dim + speed_dim) : (lat_dim + lon_dim + speed_dim + course_dim),
                ]
            )
        ]

    points = np.array([lon, lat, speed]).T.reshape(-1, 1, 3)
    segments_speed = np.concatenate([points[:-1], points[1:]], axis=1)
    points = np.array([lon, lat, [0] * seq_len]).T.reshape(-1, 1, 3)
    segments_0 = np.concatenate([points[:-1], points[1:]], axis=1)

    cmap = plt.get_cmap("viridis")  # Blue is start, yellow is end
    colors = [cmap(float(ii) / (seq_len - 1)) for ii in range(seq_len - 1)]

    if ax == None:
        fig = plt.figure()
        ax = plt.axes(projection="3d")

        for ii in range(2, seq_len - 1):
            segii = segments_speed[ii]
            (lii,) = ax.plot(segii[:, 0], segii[:, 1], segii[:, 2], color=colors[ii])
            segii = segments_0[ii]
            (lii,) = ax.plot(segii[:, 0], segii[:, 1], segii[:, 2], "--", color=colors[ii])

            lii.set_solid_capstyle("round")

        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        ax.set_zlabel("speed m/s")
    else:
        for ii in range(2, seq_len - 1):
            segii = segments_speed[ii]
            (lii,) = ax.plot(segii[:, 0], segii[:, 1], segii[:, 2], color=colors[ii])
            segii = segments_0[ii]
            (lii,) = ax.plot(segii[:, 0], segii[:, 1], segii[:, 2], "--", color=colors[ii])

            lii.set_solid_capstyle("round")

        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        ax.set_zlabel("speed m/s")

    return ax


def logitToTrack(logits, edges):
    lat_edges, lon_edges, speed_edges, course_edges = edges

    logits = logits.squeeze()

    seq_len = logits.shape[0]

    lat_dim = len(lat_edges) - 1
    lon_dim = len(lon_edges) - 1
    speed_dim = len(speed_edges) - 1
    course_dim = len(course_edges) - 1

    recon = torch.zeros(seq_len, lat_dim + lon_dim + speed_dim + course_dim)
    for t in range(seq_len):
        lat_idx = torch.argmax(logits[t, 0:lat_dim])
        lon_idx = torch.argmax(logits[t, lat_dim : (lat_dim + lon_dim)])
        speed_idx = torch.argmax(logits[t, (lat_dim + lon_dim) : (lat_dim + lon_dim + speed_dim)])
        course_idx = torch.argmax(
            logits[
                t, (lat_dim + lon_dim + speed_dim) : (lat_dim + lon_dim + speed_dim + course_dim)
            ]
        )

        recon[t, lat_idx] = 1
        recon[t, lat_dim + lon_idx] = 1
        recon[t, lat_dim + lon_dim + speed_idx] = 1
        recon[t, lat_dim + lon_dim + speed_dim + course_idx] = 1

    return recon


def plot_latents(
    indecies,
    latentFilename,
    outlierFilename,
    labels,
    classnames,
    title="",
    figurename=False,
    plotLatentTrajectories=True,
    plotLatentShiptypes=True,
    plotLatentVariance=True,
):

    with open(latentFilename, "rb") as file:
        latentData = pickle.load(file)

    with open(outlierFilename, "rb") as file:
        outlierData = pickle.load(file)

    if plotLatentTrajectories:
        plotTSNEtracjectory(indecies, latentData, outlierData, title, figurename)

    if plotLatentShiptypes:
        forTSNE = np.zeros((latentData["test_zmus"].shape[1], latentData["test_zmus"].shape[2]))
        for i in range(latentData["test_zmus"].shape[1]):
            forTSNE[i, :] = latentData["test_zmus"][latentData["test_lengths"][i] - 1, i, :]
        plot_shiptypeClusteringinLatentSpace(forTSNE, labels, classnames, figurename)

    if plotLatentVariance:
        plotLatentVarianceHistogram(latentData, figurename)


def prepareDataForTSNE(data, lengths):
    allData = np.zeros((0, 100))
    for i in range(len(lengths)):
        allData = np.concatenate([allData, data[: lengths[i], i, :]], axis=0)

    return allData


def prepareTSNEForPlot(data, lengths):
    max_length = np.max(lengths)
    allData = np.full([len(lengths), max_length, 2], np.nan)
    curindex = 0
    for i, length in enumerate(lengths):
        allData[i, :length, :] = data[curindex : (curindex + length), :]
        curindex = curindex + length

    return allData


def plotLatentVarianceHistogram(latentData, figurename):

    data = latentData["test_zmus"]
    lengths = latentData["test_lengths"]

    reshaped_data = prepareDataForTSNE(data, lengths)
    activities = np.var(reshaped_data, axis=0)

    fig, ax = plt.subplots(figsize=(10, 10))
    _ = ax.hist(activities, bins=30)
    ax.set_title("Histogram of the Variance of Posterior Means along each Dimension")

    if figurename:
        os.makedirs("model_comparisons/plots", exist_ok=True)  # <-- Add this line
        plt.savefig("model_comparisons/plots/latentVariance_" + figurename + ".png")
        plt.close()
    else:
        plt.show()


def plotTSNEtracjectory(indecies, latentData, outlierData, titles, figurename):

    fig, ax = plt.subplots(
        len(indecies), 1, constrained_layout=True, figsize=(10, len(indecies) * 10)
    )
    for k, indexes in enumerate(indecies):

        length1 = latentData["test_lengths"][indexes[0]]
        length2 = latentData["test_lengths"][indexes[1]]
        data = np.concatenate(
            [
                latentData["train_zmus"],
                latentData["test_zmus"][:, indexes[0] : indexes[0] + 1, :],
                latentData["test_zmus"][:, indexes[1] : indexes[1] + 1, :],
            ],
            axis=1,
        )
        lengths = np.concatenate([latentData["train_lengths"], [length1], [length2]], axis=0)

        tsne_reshaped = prepareDataForTSNE(data, lengths)
        tsne = TSNE(n_components=2)
        latent_embed_reshaped = tsne.fit_transform(tsne_reshaped)
        latent_embed = prepareTSNEForPlot(latent_embed_reshaped, lengths)

        # Plot
        # use [i,6:,0] to plot the track i all but first minute and embedding dim 0
        for i in range(latent_embed.shape[0] - 2):
            curLength = latentData["test_lengths"][i]
            ax[k].plot(
                latent_embed[i, 6:curLength, 0],
                latent_embed[i, 6:curLength, 1],
                color="grey",
                alpha=0.8,
                linestyle="",
                marker="o",
            )
            ax[k].plot(
                latent_embed[i, 6:curLength, 0],
                latent_embed[i, 6:curLength, 1],
                color="grey",
                alpha=0.3,
                linestyle="-",
                marker="",
            )

        # indexes[0]
        colorlist = np.where(
            outlierData["test_abnormal_points"][indexes[0]], "red", "blue"
        ).tolist()
        ax[k].plot(
            latent_embed[-2, 6:length1, 0],
            latent_embed[-2, 6:length1, 1],
            color="black",
            linestyle="-",
            marker="",
            zorder=999,
        )
        ax[k].scatter(
            latent_embed[-2, 6:length1, 0],
            latent_embed[-2, 6:length1, 1],
            color=colorlist,
            marker="o",
            linewidths=5,
            zorder=1000,
        )
        ax[k].scatter(
            latent_embed[-2, 6, 0],
            latent_embed[-2, 6, 1],
            color="black",
            marker="*",
            linewidths=5,
            zorder=1001,
        )

        # indexes[1]
        colorlist = np.where(
            outlierData["test_abnormal_points"][indexes[1]], "red", "blue"
        ).tolist()
        ax[k].plot(
            latent_embed[-1, 6:length2, 0],
            latent_embed[-1, 6:length2, 1],
            color="black",
            linestyle="-",
            marker="",
            zorder=999,
        )
        ax[k].scatter(
            latent_embed[-1, 6:length2, 0],
            latent_embed[-1, 6:length2, 1],
            color=colorlist,
            marker="o",
            linewidths=5,
            zorder=1000,
        )
        ax[k].scatter(
            latent_embed[-1, 6, 0],
            latent_embed[-1, 6, 1],
            color="black",
            marker="*",
            linewidths=5,
            zorder=1001,
        )

        ax[k].set_title(titles[k])

    if figurename:
        os.makedirs("model_comparisons/plots", exist_ok=True)  # <-- Add this line
        plt.savefig("model_comparisons/plots/latentSpaceTrajectories_" + figurename + ".png")
        plt.close()
    else:
        plt.show()


def plot_shiptypeClusteringinLatentSpace(z, labels, classnames, figurename):
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    palette = sns.color_palette()
    z = TSNE(n_components=2).fit_transform(z)

    for class_ in np.unique(labels):
        ix = np.where(labels == class_)
        color = np.expand_dims(np.array(palette[class_]), axis=0)
        ax.scatter(z[ix, 0], z[ix, 1], c=color, label=classnames[class_])

    ax.legend()

    if figurename:
        os.makedirs("model_comparisons/plots", exist_ok=True)  # <-- Add this line
        plt.savefig("model_comparisons/plots/ShiptypeClustering" + figurename + ".png")
        plt.close()
    else:
        plt.show()


###TODO
def plot_clusterAffinityinLatentSpace(figurename=False):

    if figurename:
        os.makedirs("model_comparisons/plots", exist_ok=True)  # <-- Add this line
        plt.savefig("model_comparisons/plots/latentClusterAffinity" + figurename + ".png")
        plt.close()
    else:
        plt.show()


def plot_recon(datapoint, binedges, model, device):
    """
    Plot reconstruction comparison for a single track.
    Args:
        datapoint: A single data point from the dataset, containing input and target sequences.
        binedges: Bin edges used for encoding/decoding the track data.
        model: The trained model used for generating reconstructions.
        device: The device (CPU/GPU) used for computation.
    """

    fig, ax = plt.subplots(1, 2, figsize=(20, 10))

    _, _, _, length, datainput, datatarget, _ = datapoint
    datadim = datainput.shape[1]
    datainput = datainput.to(device)
    datatarget_gpu = datatarget.to(device)

    logits = torch.zeros(length.int().item(), 1, datadim, device=device)
    _, _, _, logits, _, _, _, _ = model(
        datainput.unsqueeze(0), datatarget_gpu.unsqueeze(0), logits=logits
    )

    logits = logits.cpu()
    recon = logitToTrack(logits, binedges)

    ax[0].remove()
    ax[0] = fig.add_subplot(1, 2, 1, projection="3d")
    Plot4HotEncodedTrack(datatarget, binedges, ax[0])

    ax[1].remove()
    ax[1] = fig.add_subplot(1, 2, 2, projection="3d")
    Plot4HotEncodedTrack(recon, binedges, ax[1])


def generate_colormap(number_of_distinct_colors: int = 80):
    if number_of_distinct_colors == 0:
        number_of_distinct_colors = 80

    number_of_shades = 7
    number_of_distinct_colors_with_multiply_of_shades = int(
        ceil(number_of_distinct_colors / number_of_shades) * number_of_shades
    )

    # Create an array with uniformly drawn floats taken from <0, 1) partition
    linearly_distributed_nums = (
        np.arange(number_of_distinct_colors_with_multiply_of_shades)
        / number_of_distinct_colors_with_multiply_of_shades
    )

    # We are going to reorganise monotonically growing numbers in such way that there will be single array with saw-like pattern
    #     but each saw tooth is slightly higher than the one before
    # First divide linearly_distributed_nums into number_of_shades sub-arrays containing linearly distributed numbers
    arr_by_shade_rows = linearly_distributed_nums.reshape(
        number_of_shades, number_of_distinct_colors_with_multiply_of_shades // number_of_shades
    )

    # Transpose the above matrix (columns become rows) - as a result each row contains saw tooth with values slightly higher than row above
    arr_by_shade_columns = arr_by_shade_rows.T

    # Keep number of saw teeth for later
    number_of_partitions = arr_by_shade_columns.shape[0]

    # Flatten the above matrix - join each row into single array
    nums_distributed_like_rising_saw = arr_by_shade_columns.reshape(-1)

    # HSV colour map is cyclic (https://matplotlib.org/tutorials/colors/colormaps.html#cyclic), we'll use this property
    initial_cm = hsv(nums_distributed_like_rising_saw)

    lower_partitions_half = number_of_partitions // 2
    upper_partitions_half = number_of_partitions - lower_partitions_half

    # Modify lower half in such way that colours towards beginning of partition are darker
    # First colours are affected more, colours closer to the middle are affected less
    lower_half = lower_partitions_half * number_of_shades
    for i in range(3):
        initial_cm[0:lower_half, i] *= np.arange(0.2, 1, 0.8 / lower_half)

    # Modify second half in such way that colours towards end of partition are less intense and brighter
    # Colours closer to the middle are affected less, colours closer to the end are affected more
    for i in range(3):
        for j in range(upper_partitions_half):
            modifier = (
                np.ones(number_of_shades)
                - initial_cm[
                    lower_half + j * number_of_shades : lower_half + (j + 1) * number_of_shades, i
                ]
            )
            modifier = j * modifier / upper_partitions_half
            initial_cm[
                lower_half + j * number_of_shades : lower_half + (j + 1) * number_of_shades, i
            ] += modifier

    return ListedColormap(initial_cm)


def plotDataPoints(dataset, predicted_cluster, n=1000, figurename=False):

    lat_min, lat_max, lon_min, lon_max = getPositionalBoundaries(
        dataset.params["binedges"], zoom=8
    )

    fig = plt.figure(figsize=(10, 30))
    gs = gridspec.GridSpec(3, 1)

    ax1 = fig.add_subplot(gs[0])
    os.makedirs("model_comparisons/plots", exist_ok=True)  # <-- Add this line
    img = mpimg.imread("model_comparisons/plots/areaCustom.png")
    ax1.imshow(img, extent=[lon_min, lon_max, lat_min, lat_max])

    K = np.unique(predicted_cluster)
    K = len(K[~np.isnan(K)])
    colors = plt.cm.nipy_spectral(np.linspace(0, 1, K))

    xlist = []
    ylist = []
    speedlist = []
    courselist = []
    colorlist = []
    k = len(dataset)
    for i in range(0, k):
        _, _, label, _, length, inputs, track, _ = dataset[i]
        lon, lat, speed, course = PlotDatasetTrack(track, dataset.params["binedges"])
        xlist.extend(lon)
        ylist.extend(lat)
        speedlist.extend(speed)
        courselist.extend(course)
        colorlist.extend([j for j in predicted_cluster[i, :length].tolist()])

    ind = np.random.choice(len(xlist), size=n, replace=False)

    xlist = [xlist[j] for j in ind]
    ylist = [ylist[j] for j in ind]
    speedlist = [speedlist[j] for j in ind]
    courselist = [courselist[j] for j in ind]
    colorlist = [colorlist[j] for j in ind]

    ax1.scatter(xlist, ylist, c=colorlist, marker=".", linewidths=0.1, cmap=generate_colormap(K))
    ax1.set_xlabel("longitude")
    ax1.set_ylabel("latitude")

    ax2 = fig.add_subplot(gs[1], projection="3d")
    ax2.scatter(
        xlist, ylist, speedlist, c=colorlist, marker=".", linewidths=0.1, cmap=generate_colormap(K)
    )
    ax2.set_xlabel("longitude")
    ax2.set_ylabel("latitude")
    ax2.set_zlabel("speed")

    ax3 = fig.add_subplot(gs[2], projection="3d")
    ax3.scatter(
        xlist,
        ylist,
        courselist,
        c=colorlist,
        marker=".",
        linewidths=0.1,
        cmap=generate_colormap(K),
    )
    ax3.set_xlabel("longitude")
    ax3.set_ylabel("latitude")
    ax3.set_zlabel("course")

    if figurename:
        os.makedirs("model_comparisons/plots", exist_ok=True)  # <-- Add this line
        plt.savefig("model_comparisons/plots/clusterAffinity_" + figurename + ".png")
        plt.close()
    else:
        plt.show()


def plot_training(
    losses,
    model,
    datapoints,
    validationdata,
    binedges,
    device,
    savefig=True,
    figurename="Resultsplot",
):
    """
    Plot training and validation loss, KL divergence, and reconstruction loss over epochs.
    Args:
        losses: Tuple containing loss histories (training and validation) for loss, KL divergence, and reconstruction.
        model: The model instance (unused but kept for interface consistency).
        datapoints: List of data point indices for validation.
        validationdata: The validation dataset instance.
        binedges: The bin edges used for encoding/decoding the track data.
        device: The device (CPU/GPU) used for computation.
        savefig: Boolean flag to save the figure as a file.
        figurename: Filename string to use when saving figures.
    """

    loss_tot, kl_tot, mi_tot, recon_tot, val_loss_tot, val_kl_tot, val_mi_tot, val_recon_tot = (
        losses
    )

    fig, ax = plt.subplots(1, 3, figsize=(20, 6))
    plt.tight_layout(pad=4.0)

    # Loss curves only
    ax[0].plot(loss_tot, label="Training Loss")
    ax[0].plot(val_loss_tot, label="Validation Loss")
    ax[0].set_title("Loss")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Loss")
    ax[0].legend()
    ax[0].grid(True)

    ax[1].plot(kl_tot, label="Training KL-divergence")
    ax[1].plot(val_kl_tot, label="Validation KL-divergence")
    ax[1].set_title("KL Divergence")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("KL")
    ax[1].legend()
    ax[1].grid(True)

    ax[2].plot(recon_tot, label="Training Reconstruction")
    ax[2].plot(val_recon_tot, label="Validation Reconstruction")
    ax[2].set_title("Reconstruction Loss")
    ax[2].set_xlabel("Epoch")
    ax[2].set_ylabel("Loss")
    ax[2].legend()
    ax[2].grid(True)

    if savefig:
        os.makedirs("model_comparisons/plots", exist_ok=True)  # <-- Add this line
        plt.savefig("model_comparisons/plots/Results" + figurename + ".png")
        plt.close()
    else:
        plt.show()


def plot_KL_evolution(kullbackLeiblerDivergence, title="", figurename=False):

    # kullbackLeiblerDivergence Epoch X latent matrix
    fig = plt.figure(figsize=(7, 7))
    ax = sns.heatmap(-np.sort(-kullbackLeiblerDivergence, axis=-1), cmap="Greys")
    ax.set_title(title)
    ax.set_xlabel("Dimension")
    ax.set_ylabel("Epoch")

    if figurename:
        os.makedirs("model_comparisons/plots", exist_ok=True)  # <-- Add this line
        plt.savefig("model_comparisons/plots/KLdivergence" + figurename + ".png")
        plt.close()
    else:
        plt.show()
