"""
dataset_utils.py
----------------
Utility functions and classes for handling AIS datasets, ship type conversions, and feature vector creation.

This module provides:
- Ship type conversion utilities
- Class name mappings
- Dense vector creation for trajectory updates
- General type conversion
"""

import os
import pickle

import numpy as np
import pandas as pd
import torch


def convertShipTypeToName(shipType):
    """
    Convert a numeric ship type code to a human-readable ship type name.
    Args:
        shipType (str): Numeric ship type code as string.
    Returns:
        str: Ship type name, or np.nan if not found.
    """
    choices = {
        "20": "Wing in Ground",
        "21": "Wing in Ground",
        "22": "Wing in Ground",
        "23": "Wing in Ground",
        "24": "Wing in Ground",
        "25": "Wing in Ground",
        "26": "Wing in Ground",
        "27": "Wing in Ground",
        "28": "Wing in Ground",
        "29": "SAR Aircraft",
        "30": "Fishing",
        "31": "Tug",
        "32": "Tug",
        "33": "Dredger",
        "34": "Dive Vessel",
        "35": "Military",
        "36": "Sailing",
        "37": "Pleasure",
        "40": "High Speed Vessel",
        "41": "High Speed Vessel",
        "42": "High Speed Vessel",
        "43": "High Speed Vessel",
        "44": "High Speed Vessel",
        "45": "High Speed Vessel",
        "46": "High Speed Vessel",
        "47": "High Speed Vessel",
        "48": "High Speed Vessel",
        "49": "High Speed Vessel",
        "50": "Pilot",
        "51": "SAR Ship",
        "52": "Tug",
        "53": "Port Tender",
        "54": "Anti-Pollution",
        "55": "Law Enforcement",
        "56": "Local Vessel",  # Local Vessel
        "57": "Local Vessel",
        "58": "Medical Transfer",
        "59": "Special Craft",  # eg construction at windmills
        "60": "Passenger",
        "61": "Passenger",
        "62": "Passenger",
        "63": "Passenger",
        "64": "Passenger",
        "65": "Passenger",
        "66": "Passenger",
        "67": "Passenger",
        "68": "Passenger",
        "69": "Passenger",
        "70": "Cargo",
        "71": "Cargo",
        "72": "Cargo",
        "73": "Cargo",
        "74": "Cargo",
        "75": "Cargo",
        "76": "Cargo",
        "77": "Cargo",
        "78": "Cargo",
        "79": "Cargo",
        "80": "Tanker",
        "81": "Tanker",
        "82": "Tanker",
        "83": "Tanker",
        "84": "Tanker",
        "85": "Tanker",
        "86": "Tanker",
        "87": "Tanker",
        "88": "Tanker",
        "89": "Tanker",
        "90": "Other",
        "91": "Other",
        "92": "Other",
        "93": "Other",
        "94": "Other",
        "95": "Other",
        "96": "Other",
        "97": "Other",
        "98": "Other",
        "99": "Other",
    }

    return choices.get(shipType, np.nan)


def classNames():
    """
    Return the list of ship class names used in the dataset.
    Returns:
        np.array: Array of class names.
        int: Number of classes.
    """
    names = [
        "Cargo",
        "Tanker",
        "Fishing",
        "Passenger",
        "Sailing",
        "Pleasure",
        "High Speed Vessel",
        "Military",
        "Law Enforcement",
        "Pilot",
        "Tug",
        "Dredger",
        "Dive Vessel",
        "Port Tender",
        "Anti-Pollution",
        "Medical Transfer",
        "Local Vessel",
        "Special Craft",
        "SAR Ship",
        "SAR Aircraft",
        "Wing in Ground",
        "Other",
    ]

    return np.array(names), len(names)


def classNames_new():
    """
    Return a simplified list of ship class names for new general types.
    Returns:
        np.array: Array of new class names.
        int: Number of classes.
    """
    names = ["Other", "Service", "Passenger", "Fishing", "Commercial"]
    return np.array(names), len(names)


def convertGeneralTypeToName(general_type):
    """
    Convert a general type string to a standardized name.
    Args:
        general_type (str): General type string.
    Returns:
        str: Standardized type name.
    """
    type_mapping = {
        "Other": "Other",
        "Service": "Service",
        "Passenger": "Passenger",
        "Fishing": "Fishing",
        "Commercial": "Commercial",
    }
    return type_mapping.get(general_type, "Other")


def createDenseVector(update, lat_edges, lon_edges, speed_edges, course_edges):
    """
    Create a dense one-hot vector encoding for a trajectory update.
    Args:
        update (dict): Dictionary with keys 'lat', 'lon', 'speed', 'course'.
        lat_edges, lon_edges, speed_edges, course_edges (np.array): Bin edges for each feature.
    Returns:
        np.array: Dense one-hot vector encoding the update.
    """
    lat_dim = len(lat_edges) - 1
    lon_dim = len(lon_edges) - 1
    sog_dim = len(speed_edges) - 1
    cog_dim = len(course_edges) - 1
    # Take max to fix case when value = lowestEdge
    lat_idx = np.min([lat_dim, np.max([1, np.digitize(update["lat"], lat_edges, right=True)])])
    lon_idx = np.min([lon_dim, np.max([1, np.digitize(update["lon"], lon_edges, right=True)])])
    sog_idx = np.min([sog_dim, np.max([1, np.digitize(update["speed"], speed_edges, right=True)])])
    cog_idx = np.min(
        [cog_dim, np.max([1, np.digitize(update["course"], course_edges, right=True)])]
    )
    data_dim = lat_dim + lon_dim + sog_dim + cog_dim
    dense_vect = np.zeros(data_dim)
    try:
        dense_vect[lat_idx - 1] = 1
        dense_vect[lat_dim + lon_idx - 1] = 1
        dense_vect[lat_dim + lon_dim + sog_idx - 1] = 1
        dense_vect[lat_dim + lon_dim + sog_dim + cog_idx - 1] = 1
    except Exception as e:
        # Raise a descriptive error for debugging
        raise ValueError(f"Error encoding update {update}: {e}")
    return dense_vect


def FourHotEncode(track, edges):
    """
    Apply dense one-hot encoding to each update in a track using provided bin edges.
    Args:
        track (pd.DataFrame): DataFrame with columns ['lat','lon','speed','course'] for a vessel track.
        edges (tuple): Tuple of arrays (lat_edges, lon_edges, speed_edges, course_edges).
    Returns:
        np.ndarray: 2D array where each row is a one-hot encoded update.
    """
    lat_edges, lon_edges, speed_edges, course_edges = edges

    EncodedTrack = track.apply(
        createDenseVector, axis=1, args=(lat_edges, lon_edges, speed_edges, course_edges)
    )
    EncodedTrack = np.array(EncodedTrack.to_list())

    return EncodedTrack


class AISDataset(torch.utils.data.Dataset):
    """
    Dataset for AIS trajectory sequences.
    Provides sequence extraction, preprocessing (standardize or max-min), and label handling for PyTorch training.
    """

    def __init__(
        self,
        infoPath,
        seq_len,
        train_preproc=None,
        preproc_method="standardize",
        known_labels=1,
        combined=False,
    ):
        """
        Initialize AISDataset.
        Args:
            infoPath (str): Path to pickle file with dataset parameters and indices.
            seq_len (int): Maximum sequence length for segments.
            train_preproc (tuple or None): Precomputed preprocessing parameters.
            preproc_method (str): 'standardize' or 'maxmin'.
            known_labels (int): Flag for known label handling (unused).
            combined (bool): If True, combine train and test indices.
        """
        self.Infopath = infoPath
        self.maxLength = seq_len
        self.preproc_method = preproc_method
        self.train_preproc = train_preproc

        self.classnames, _ = classNames()

        with open(self.Infopath, "rb") as f:
            self.params = pickle.load(f)

        if combined:
            self.indicies = self.params["indicies"]
        elif train_preproc == None:
            self.indicies = self.params["trainIndicies"]
        else:
            self.indicies = self.params["testIndicies"]
        print(f"Dataset length: {len(self.indicies)}")

        self.datapath = os.path.join(
            os.path.dirname(self.Infopath), os.path.basename(self.params["dataFileName"])
        )
        self.data, self.lookupidx = self.extractSegments()
        self.datasetN = len(self.data)

        self.datadim = 5

        self.labels, self.lengths, self.trackIds, self.mmsis = self.getLabels()

        self.known_labels = (self.labels != -1).tolist()
        self.known_labels = [int(val) for val in self.known_labels]

        if self.train_preproc == None:
            if self.preproc_method == "standadize":
                self.train_preproc = self.computeMeanStd()
            elif self.preproc_method == "maxmin":
                self.train_preproc = self.computeMinMax()

        if self.preproc_method == "standadize":
            self.mean, self.std = self.train_preproc
        elif self.preproc_method == "maxmin":
            self.mins, self.maxs = self.train_preproc

    def __len__(self):
        """Return the number of sequence segments in the dataset."""
        return self.datasetN

    def __getitem__(self, idx):
        """
        Retrieve the idx-th data segment.
        Returns tuple: (mmsi, timestamps, label, known_label, length, inputs, targets, inputs_reversed).
        """
        # index selection
        index = self.lookupidx[idx]
        mmsi = self.mmsis[index]
        label = self.labels[index]
        known_label = self.known_labels[index]
        timestamps = self.data[idx][:, 0]
        length = self.data[idx].shape[0]

        targets = torch.tensor(self.data[idx][:, 1:], dtype=torch.float)

        course = torch.cat(
            [
                torch.sin(torch.deg2rad(targets[:, 3])).unsqueeze(1),
                torch.cos(torch.deg2rad(targets[:, 3])).unsqueeze(1),
            ],
            dim=1,
        )

        if self.preproc_method == "standadize":
            inputs = torch.cat([targets[:, :3], course], dim=1)
            inputs = (inputs - self.mean) / self.std
        elif self.preproc_method == "maxmin":
            inputs = 2 * (targets[:, :3] - self.mins) / (self.maxs - self.mins) - 1
            inputs = torch.cat([inputs, course], dim=1)

        # Removed legacy commented-out manual loading and preprocessing
        inputs_reversed = torch.flip(inputs, dims=[0])

        return (
            mmsi,
            timestamps,
            label,
            known_label,
            torch.tensor(length, dtype=torch.long),
            inputs,
            targets,
            inputs_reversed,
        )
        # return  torch.tensor(track['mmsi']), np.array(track['timestamp']), torch.tensor(label), torch.tensor(known_label), torch.tensor(length, dtype=torch.long), inputs, targets, inputs_reversed

    def extractSegments(self):
        """
        Extract sequence segments from raw track indices.
        Returns:
            data (list of np.ndarray): List of [timestamp, lat, lon, speed, course] arrays for segments.
            indicies (list of int): Corresponding indices mapping back to original tracks.
        """

        data = []
        indicies = []
        for j, index in enumerate(self.indicies):
            with open(self.datapath, "rb") as file:
                file.seek(index)
                track = pickle.load(file)

            tmpdf = pd.DataFrame(track)
            tmpdf["course"] = tmpdf["course"].fillna(value=0)
            tmp = tmpdf[["timestamp", "lat", "lon", "speed", "course"]].to_numpy()

            if track["track_length"] <= self.maxLength:
                data.append(tmp)
                indicies.append(j)
            else:
                tmp = [
                    tmp[i : (i + self.maxLength), :]
                    for i in range(track["track_length"] - self.maxLength + 1)
                ]
                data.extend(tmp)
                indicies.extend([j] * len(tmp))

        # data = np.concatenate(data, axis = 0)

        return data, indicies

    def computeMeanStd(self):
        """
        Compute mean and standard deviation for each feature across all segments.
        Uses Welford's online algorithm for numerical stability.
        Returns:
            mean (torch.Tensor): Mean vector [lat, lon, speed, course_sin, course_cos].
            std (torch.Tensor): Standard deviation vector.
        """

        # For a new value newValue, compute the new count, new mean, the new M2.
        # mean accumulates the mean of the entire dataset
        # M2 aggregates the squared distance from the mean
        # count aggregates the number of samples seen so far
        def update(existingAggregate, newValue):
            (count, mean, M2) = existingAggregate
            count += 1
            delta = newValue - mean
            mean += delta / count
            delta2 = newValue - mean
            M2 += delta * delta2
            return (count, mean, M2)

        # Retrieve the mean, variance and sample variance from an aggregate
        def finalize(existingAggregate):
            (count, mean, M2) = existingAggregate
            if count < 2:
                return float("nan")
            else:
                (mean, variance, sampleVariance) = (mean, M2 / count, M2 / (count - 1))
                return (mean, variance, sampleVariance)

        lat_calc = (0, 0, 0)
        lon_calc = (0, 0, 0)
        speed_calc = (0, 0, 0)
        course_sin_calc = (0, 0, 0)
        course_cos_calc = (0, 0, 0)
        for index in self.indicies:
            with open(self.datapath, "rb") as file:
                file.seek(index)
                track = pickle.load(file)
            tmpdf = pd.DataFrame(track)

            tmpdf = pd.DataFrame(track)
            tmpdf["course"] = tmpdf["course"].fillna(value=0)
            course = torch.cat(
                [
                    torch.sin(
                        torch.deg2rad(torch.tensor(tmpdf["course"].values, dtype=torch.float))
                    ).unsqueeze(1),
                    torch.cos(
                        torch.deg2rad(torch.tensor(tmpdf["course"].values, dtype=torch.float))
                    ).unsqueeze(1),
                ],
                dim=1,
            )

            tmp = torch.tensor(tmpdf[["lat", "lon", "speed", "course"]].values, dtype=torch.float)
            tmp = torch.cat([tmp[:, :3], course], dim=1)

            for i in range(tmp.shape[0]):
                lat_calc = update(lat_calc, tmp[i, 0])
                lon_calc = update(lon_calc, tmp[i, 1])
                speed_calc = update(speed_calc, tmp[i, 2])
                course_sin_calc = update(course_sin_calc, tmp[i, 3])
                course_cos_calc = update(course_cos_calc, tmp[i, 4])

        (lat_mean, lat_var, _) = finalize(lat_calc)
        (lon_mean, lon_var, _) = finalize(lon_calc)
        (speed_mean, speed_var, _) = finalize(speed_calc)
        (course_sin_mean, course_sin_var, _) = finalize(course_sin_calc)
        (course_cos_mean, course_cos_var, _) = finalize(course_cos_calc)

        return torch.tensor(
            [lat_mean, lon_mean, speed_mean, course_sin_mean, course_cos_mean], dtype=torch.float
        ), torch.sqrt(
            torch.tensor(
                [lat_var, lon_var, speed_var, course_sin_var, course_cos_var], dtype=torch.float
            )
        )

    def computeMinMax(self):
        """
        Compute min and max values for lat, lon, speed features for scaling.
        Returns:
            mins (np.ndarray): Minimum values [lat_min, lon_min, speed_min].
            maxs (np.ndarray): Maximum values [lat_max, lon_max, speed_max].
        """
        mins = np.ones(3) * np.inf
        maxs = np.ones(3) * -np.inf

        for index in self.indicies:
            with open(self.datapath, "rb") as file:
                file.seek(index)
                track = pickle.load(file)
                tmpdf = pd.DataFrame(track)
                tmp = tmpdf[["lat", "lon", "speed"]].to_numpy()

                mins = np.minimum(mins, np.amin(tmp, axis=0))
                maxs = np.maximum(maxs, np.amax(tmp, axis=0))

        return torch.tensor(mins, dtype=torch.float), torch.tensor(maxs, dtype=torch.float)

    def getLabels(self):
        """
        Retrieve labels, track lengths, track IDs, and MMSIs for all segments.
        Returns:
            labels (np.ndarray): Numeric label for each segment.
            lengths (np.ndarray): Sequence lengths of segments.
            trackIds (list): Original track indices.
            mmsis (list): MMSI numbers of vessels.
        """

        labels = []
        lengths = []
        trackIds = []
        mmsis = []
        with torch.no_grad():
            for index in self.indicies:
                with open(self.datapath, "rb") as file:
                    file.seek(index)
                    track = pickle.load(file)
                    typeName = convertShipTypeToName(str(track["shiptype"]))

                    if typeName is not np.nan:
                        labels.append(np.where(typeName == self.classnames)[0][0])
                    else:
                        labels.append(-1)

                    if "trackID" in track:
                        trackIds.append(track["trackID"])
                    else:
                        mmsis.append(track["mmsi"])

                    lengths.append(track["track_length"])

        return (
            torch.tensor(labels),
            torch.tensor(lengths),
            torch.tensor(trackIds),
            torch.tensor(mmsis),
        )

    def getDataPoint(self, idx):

        index = self.indicies[idx]

        with open(self.datapath, "rb") as file:
            file.seek(index)
            track = pickle.load(file)

        return pd.DataFrame(track)

    def reconstruct(self, encodedTrack, binedges):
        """
        Reconstruct the original features from the encoded track using the inverse of the applied preprocessing.
        Args:
            encodedTrack (torch.Tensor): The encoded track tensor.
            binedges: The bin edges used for encoding (not used in this function but kept for compatibility).
        Returns:
            torch.Tensor: The reconstructed original features.
        """
        lat_edges, lon_edges, speed_edges, course_edges = binedges

        seq_len = encodedTrack.shape[0]

        lat_dim = len(lat_edges) - 1
        lon_dim = len(lon_edges) - 1
        speed_dim = len(speed_edges) - 1
        course_dim = len(course_edges) - 1

        recon = torch.zeros(seq_len, lat_dim + lon_dim + speed_dim + course_dim)
        for t in range(seq_len):
            lat_idx = torch.argmax(encodedTrack[t, 0:lat_dim])
            lon_idx = torch.argmax(encodedTrack[t, lat_dim : (lat_dim + lon_dim)])
            speed_idx = torch.argmax(
                encodedTrack[t, (lat_dim + lon_dim) : (lat_dim + lon_dim + speed_dim)]
            )
            course_idx = torch.argmax(
                encodedTrack[
                    t,
                    (lat_dim + lon_dim + speed_dim) : (lat_dim + lon_dim + speed_dim + course_dim),
                ]
            )

            recon[t, lat_idx] = 1
            recon[t, lat_dim + lon_idx] = 1
            recon[t, lat_dim + lon_dim + speed_idx] = 1
            recon[t, lat_dim + lon_dim + speed_dim + course_idx] = 1

        return recon


class CombinedAISDataset_TrAISformer(torch.utils.data.Dataset):
    """
    TrAISformer version of CombinedAISDataset that provides 4D input (lat, lon, speed, course)
    normalized to [0,1) range using maxmin preprocessing.
    """

    def __init__(self, infoPaths, seq_len, train_preproc=None):
        self.maxLength = seq_len
        self.train_preproc = train_preproc
        self.classnames, _ = classNames()
        self.datadim = 4  # lat, lon, speed, course

        # 1. Read all data from all files into memory first
        print("Reading and combining data from all files for TrAISformer...")
        all_tracks_data = []
        all_labels = []
        all_mmsis = []
        all_lengths = []
        all_binedges = []
        all_params = []

        for infoPath in infoPaths:
            with open(infoPath, "rb") as f:
                params = pickle.load(f)

            datapath = os.path.join(
                os.path.dirname(infoPath), os.path.basename(params["dataFileName"])
            )

            for index in params["indicies"]:
                with open(datapath, "rb") as file:
                    file.seek(index)
                    track = pickle.load(file)

                # --- Extract Data ---
                tmpdf = pd.DataFrame(track)
                tmpdf["course"] = tmpdf["course"].fillna(value=0)
                # Store as [timestamp, lat, lon, speed, course] - 4D for TrAISformer
                track_data = tmpdf[["timestamp", "lat", "lon", "speed", "course"]].to_numpy()

                # --- Extract Labels and Metadata ---
                typeName = convertShipTypeToName(str(track["shiptype"]))
                label = (
                    np.where(typeName == self.classnames)[0][0] if typeName is not np.nan else -1
                )

                all_tracks_data.append(track_data)
                all_labels.append(label)
                all_mmsis.append(track["mmsi"])
                all_lengths.append(track["track_length"])
                all_binedges.append(params["binedges"])
                all_params.append(params)

        # 2. Segment long tracks
        print("Segmenting tracks for TrAISformer...")
        self.data = []
        self.labels = []
        self.mmsis = []
        self.lengths = []

        for i, track_data in enumerate(all_tracks_data):
            track_len = all_lengths[i]
            if track_len <= self.maxLength:
                self.data.append(track_data)
                self.labels.append(all_labels[i])
                self.mmsis.append(all_mmsis[i])
                self.lengths.append(track_len)
            else:
                # Create multiple segments from one long track
                num_segments = track_len - self.maxLength + 1
                for j in range(num_segments):
                    segment = track_data[j : (j + self.maxLength), :]
                    self.data.append(segment)
                    self.labels.append(all_labels[i])
                    self.mmsis.append(all_mmsis[i])
                    self.lengths.append(self.maxLength)

        self.datasetN = len(self.data)
        self.labels = torch.tensor(self.labels)
        self.known_labels = (self.labels != -1).tolist()
        self.known_labels = [int(val) for val in self.known_labels]
        print(f"Combined TrAISformer dataset created with {self.datasetN} total segments.")

        # 4. Create a 'params' attribute for compatibility
        lat_edges_list = [edges[0] for edges in all_binedges]
        lon_edges_list = [edges[1] for edges in all_binedges]
        speed_edges_list = [edges[2] for edges in all_binedges]
        course_edges_list = [edges[3] for edges in all_binedges]

        binedges = (
            np.unique(np.concatenate(lat_edges_list)),
            np.unique(np.concatenate(lon_edges_list)),
            np.unique(np.concatenate(speed_edges_list)),
            np.unique(np.concatenate(course_edges_list)),
        )

        min_track_length = min([params["minTrackLength"] for params in all_params])
        max_track_length = max([params["maxTrackLength"] for params in all_params])

        self.params = {
            "minTrackLength": min_track_length,
            "maxTrackLength": max_track_length,
            "binedges": binedges,
        }

        # 3. Compute combined Min/Max if not provided
        if self.train_preproc is None:
            print("Computing min/max over the entire combined dataset for TrAISformer...")
            self.train_preproc = self.computeMinMax()

        self.mins, self.maxs = self.train_preproc

    def computeMinMax(self):
        mins = np.ones(4) * np.inf  # lat, lon, speed, course
        maxs = np.ones(4) * -np.inf

        for segment in self.data:
            # segment contains [timestamp, lat, lon, speed, course]
            data_values = segment[:, 1:]  # Skip timestamp
            mins = np.minimum(mins, np.amin(data_values, axis=0))
            maxs = np.maximum(maxs, np.amax(data_values, axis=0))

        return torch.tensor(mins, dtype=torch.float), torch.tensor(maxs, dtype=torch.float)

    def __len__(self):
        return self.datasetN

    def __getitem__(self, idx):
        index = self.lookupidx[idx]
        mmsi = self.mmsis[index]
        label = self.labels[index]
        known_label = self.known_labels[index]
        timestamps = self.data[idx][:, 0]
        length = self.data[idx].shape[0]

        targets = torch.tensor(self.data[idx][:, 1:], dtype=torch.float)

        # For TrAISformer: normalize to [0,1) and keep 4D (lat, lon, speed, course)
        inputs = (targets - self.mins) / (self.maxs - self.mins)
        # Ensure values are in [0,1) by clamping
        inputs = torch.clamp(inputs, 0, 0.999999)

        inputs_reversed = torch.flip(inputs, dims=[0])

        return (
            mmsi,
            timestamps,
            label,
            known_label,
            torch.tensor(length, dtype=torch.long),
            inputs,
            targets,
            inputs_reversed,
        )

    def extractSegments(self):
        data = []
        indicies = []
        for j, index in enumerate(self.indicies):
            with open(self.datapath, "rb") as file:
                file.seek(index)
                track = pickle.load(file)

            tmpdf = pd.DataFrame(track)
            tmpdf["course"] = tmpdf["course"].fillna(value=0)
            tmp = tmpdf[["timestamp", "lat", "lon", "speed", "course"]].to_numpy()

            if track["track_length"] <= self.maxLength:
                data.append(tmp)
                indicies.append(j)
            else:
                tmp = [
                    tmp[i : (i + self.maxLength), :]
                    for i in range(track["track_length"] - self.maxLength + 1)
                ]
                data.extend(tmp)
                indicies.extend([j] * len(tmp))

        return data, indicies

    def computeMinMax(self):
        mins = np.ones(4) * np.inf  # lat, lon, speed, course
        maxs = np.ones(4) * -np.inf

        for index in self.indicies:
            with open(self.datapath, "rb") as file:
                file.seek(index)
                track = pickle.load(file)
                tmpdf = pd.DataFrame(track)
                tmpdf["course"] = tmpdf["course"].fillna(value=0)
                tmp = tmpdf[["lat", "lon", "speed", "course"]].to_numpy()

                mins = np.minimum(mins, np.amin(tmp, axis=0))
                maxs = np.maximum(maxs, np.amax(tmp, axis=0))

        return torch.tensor(mins, dtype=torch.float), torch.tensor(maxs, dtype=torch.float)

    def getLabels(self):
        labels = []
        lengths = []
        trackIds = []
        mmsis = []
        with torch.no_grad():
            for index in self.indicies:
                with open(self.datapath, "rb") as file:
                    file.seek(index)
                    track = pickle.load(file)
                    typeName = convertShipTypeToName(str(track["shiptype"]))

                    if typeName is not np.nan:
                        labels.append(np.where(typeName == self.classnames)[0][0])
                    else:
                        labels.append(-1)

                    if "trackID" in track:
                        trackIds.append(track["trackID"])
                    else:
                        mmsis.append(track["mmsi"])

                    lengths.append(track["track_length"])

        return (
            torch.tensor(labels),
            torch.tensor(lengths),
            torch.tensor(trackIds),
            torch.tensor(mmsis),
        )

    def getDataPoint(self, idx):
        index = self.indicies[idx]

        with open(self.datapath, "rb") as file:
            file.seek(index)
            track = pickle.load(file)

        return pd.DataFrame(track)

    def reconstruct(self, encodedTrack, binedges):
        # Denormalize from [0,1) back to original scale
        recon = encodedTrack * (self.maxs - self.mins) + self.mins
        return recon


class CombinedAISDataset(torch.utils.data.Dataset):
    """
    A custom Dataset class that reads and combines data from multiple
    datasetInfo.pkl files into a single, unified dataset.
    It calculates preprocessing statistics (mean/std) over the entire
    combined dataset.
    """

    def __init__(self, infoPaths, seq_len, preproc_method="standadize", train_preproc=None):
        self.maxLength = seq_len
        self.preproc_method = preproc_method
        self.train_preproc = train_preproc
        self.classnames, _ = classNames()
        self.datadim = 5

        # 1. Read all data from all files into memory first
        print("Reading and combining data from all files...")
        all_tracks_data = []
        all_labels = []
        all_mmsis = []
        all_lengths = []
        all_binedges = []
        all_params = []

        for infoPath in infoPaths:
            with open(infoPath, "rb") as f:
                params = pickle.load(f)

            datapath = os.path.join(
                os.path.dirname(infoPath), os.path.basename(params["dataFileName"])
            )

            for index in params["indicies"]:
                with open(datapath, "rb") as file:
                    file.seek(index)
                    track = pickle.load(file)

                # --- Extract Data ---
                tmpdf = pd.DataFrame(track)
                tmpdf["course"] = tmpdf["course"].fillna(value=0)
                # Store as [timestamp, lat, lon, speed, course]
                track_data = tmpdf[["timestamp", "lat", "lon", "speed", "course"]].to_numpy()

                # --- Extract Labels and Metadata ---
                typeName = convertShipTypeToName(str(track["shiptype"]))
                label = (
                    np.where(typeName == self.classnames)[0][0] if typeName is not np.nan else -1
                )

                all_tracks_data.append(track_data)
                all_labels.append(label)
                all_mmsis.append(track["mmsi"])
                all_lengths.append(track["track_length"])
                all_binedges.append(params["binedges"])  # Store binedges for each dataset
                all_params.append(params)  # Store params for each dataset

        # 2. Segment long tracks
        print("Segmenting tracks...")
        self.data = []
        self.labels = []
        self.mmsis = []
        self.lengths = []

        for i, track_data in enumerate(all_tracks_data):
            track_len = all_lengths[i]
            if track_len <= self.maxLength:
                self.data.append(track_data)
                self.labels.append(all_labels[i])
                self.mmsis.append(all_mmsis[i])
                self.lengths.append(track_len)
            else:
                # Create multiple segments from one long track
                num_segments = track_len - self.maxLength + 1
                for j in range(num_segments):
                    segment = track_data[j : (j + self.maxLength), :]
                    self.data.append(segment)
                    self.labels.append(all_labels[i])
                    self.mmsis.append(all_mmsis[i])
                    self.lengths.append(self.maxLength)

        self.datasetN = len(self.data)
        self.labels = torch.tensor(self.labels)
        self.known_labels = (self.labels != -1).tolist()
        self.known_labels = [int(val) for val in self.known_labels]
        print(f"Combined dataset created with {self.datasetN} total segments.")

        # 4. Create a 'params' attribute for compatibility with downstream code.
        # The min/max length is based on the final segments, not the original tracks.
        # Transpose to get lists for each feature
        lat_edges_list = [edges[0] for edges in all_binedges]
        lon_edges_list = [edges[1] for edges in all_binedges]
        speed_edges_list = [edges[2] for edges in all_binedges]
        course_edges_list = [edges[3] for edges in all_binedges]

        # Take the union of all unique values for each feature
        binedges = (
            np.unique(np.concatenate(lat_edges_list)),
            np.unique(np.concatenate(lon_edges_list)),
            np.unique(np.concatenate(speed_edges_list)),
            np.unique(np.concatenate(course_edges_list)),
        )

        # Combine min/max track length
        min_track_length = min([params["minTrackLength"] for params in all_params])
        max_track_length = max([params["maxTrackLength"] for params in all_params])

        self.params = {
            "minTrackLength": min_track_length,
            "maxTrackLength": max_track_length,
            "binedges": binedges,
        }

        # 3. Compute combined Mean/Std if not provided
        if self.train_preproc is None:
            print("Computing mean and std over the entire combined dataset...")
            if self.preproc_method == "standadize":
                self.train_preproc = self.computeMeanStd()
            # Add other preproc methods like min/max if needed

        if self.preproc_method == "standadize":
            self.mean, self.std = self.train_preproc

    def computeMeanStd(self):
        # This function now runs over the combined self.data in memory
        # (Re-implementing your logic here for clarity)
        def update(existingAggregate, newValue):
            (count, mean, M2) = existingAggregate
            count += 1
            delta = newValue - mean
            mean += delta / count
            delta2 = newValue - mean
            M2 += delta * delta2
            return (count, mean, M2)

        def finalize(existingAggregate):
            (count, mean, M2) = existingAggregate
            return (mean, (M2 / count) ** 0.5) if count >= 2 else (float("nan"), float("nan"))

        aggs = [(0, 0.0, 0.0) for _ in range(5)]  # lat, lon, speed, sin, cos
        for segment in self.data:
            targets = torch.tensor(segment[:, 1:], dtype=torch.float)
            course = torch.cat(
                [
                    torch.sin(torch.deg2rad(targets[:, 3])).unsqueeze(1),
                    torch.cos(torch.deg2rad(targets[:, 3])).unsqueeze(1),
                ],
                dim=1,
            )
            features = torch.cat([targets[:, :3], course], dim=1)
            for i in range(features.shape[0]):
                for v in range(5):
                    aggs[v] = update(aggs[v], features[i, v])

        means, stds = [], []
        for agg in aggs:
            mean, std = finalize(agg)
            means.append(mean)
            stds.append(std)

        return torch.tensor(means, dtype=torch.float), torch.tensor(stds, dtype=torch.float)

    def __len__(self):
        return self.datasetN

    def __getitem__(self, idx):
        # All data is already in memory, so this is fast
        segment_data = self.data[idx]
        mmsi = self.mmsis[idx]
        label = self.labels[idx]
        known_label = self.known_labels[idx]
        timestamps = segment_data[:, 0]
        length = segment_data.shape[0]

        targets = torch.tensor(segment_data[:, 1:], dtype=torch.float)  # lat, lon, speed, course

        # Normalize to [0,1) for TrAISformer
        inputs = (targets - self.mins) / (self.maxs - self.mins)
        inputs = torch.clamp(inputs, 0, 0.999999)

        inputs_reversed = torch.flip(inputs, dims=[0])

        return (
            mmsi,
            timestamps,
            label,
            known_label,
            torch.tensor(length, dtype=torch.long),
            inputs,
            targets,
            inputs_reversed,
        )


class AISDataset_discrete(torch.utils.data.Dataset):
    def __init__(self, infoPath, train_mean=None, known_labels=1, combined=False):
        self.Infopath = infoPath

        self.classnames, _ = classNames()

        with open(self.Infopath, "rb") as f:
            self.params = pickle.load(f)

        if combined:
            self.indicies = self.params["indicies"]
        elif train_mean == None:
            self.indicies = self.params["trainIndicies"]
        else:
            self.indicies = self.params["testIndicies"]

        self.datapath = os.path.join(
            os.path.dirname(self.Infopath), os.path.basename(self.params["dataFileName"])
        )
        self.datasetN = len(self.indicies)

        lat_edges, lon_edges, speed_edges, course_edges = self.params["binedges"]
        self.datadim = len(lat_edges) + len(lon_edges) + len(speed_edges) + len(course_edges) - 4

        self.labels, self.lengths, self.trackIds, self.mmsis = self.getLabels()

        self.maxLength = torch.max(self.lengths)
        self.temporalMask = (
            torch.arange(self.maxLength, device="cpu")[:, None] < self.lengths[None, :]
        )  # max_seq_len X len(dataset)

        self.known_labels = (self.labels != -1).tolist()
        self.known_labels = [int(val) for val in self.known_labels]

        if train_mean == None:
            self.mean = self.computeMean()
        else:
            self.mean = train_mean

    def __len__(self):
        return self.datasetN

    def __getitem__(self, idx):

        index = self.indicies[idx]

        with open(self.datapath, "rb") as file:
            file.seek(index)
            track = pickle.load(file)

        tmpdf = pd.DataFrame(track)
        tmpdf["course"] = tmpdf["course"].fillna(value=0)
        encodedTrack = FourHotEncode(tmpdf, self.params["binedges"])

        typeName = convertShipTypeToName(str(track["shiptype"]))
        label = np.where(typeName == self.classnames)[0][0] if typeName is not np.nan else -1
        targets = torch.tensor(encodedTrack, dtype=torch.float)  # seq_len X data_dim
        inputs = targets - self.mean
        inputs_reversed = torch.flip(inputs, dims=[0])
        known_label = self.known_labels[idx]
        length = track["track_length"]

        return (
            torch.tensor(track["mmsi"]),
            np.array(track["timestamp"]),
            torch.tensor(label),
            torch.tensor(known_label),
            torch.tensor(length, dtype=torch.long),
            inputs,
            targets,
            inputs_reversed,
        )

    def computeMean(self):
        """
        Compute the mean encoding for each feature across all segments.
        Returns:
            torch.Tensor: Mean encoding vector.
        """

        sum_all = np.zeros(self.datadim)
        total_updates = 0

        for index in self.indicies:
            with open(self.datapath, "rb") as file:
                file.seek(index)
                track = pickle.load(file)
                tmpdf = pd.DataFrame(track)
                tmpdf["course"] = tmpdf["course"].fillna(value=0)
                encodedTrack = FourHotEncode(tmpdf, self.params["binedges"])
                sum_all += np.sum(encodedTrack, axis=0)  # Sum over all t
                total_updates += track["track_length"]

        mean = sum_all / total_updates

        return torch.tensor(mean, dtype=torch.float)

    def getLabels(self):
        """
        Retrieve labels, track lengths, and MMSIs for all segments.
        Returns:
            labels (np.ndarray): Numeric label for each segment.
            lengths (np.ndarray): Sequence lengths of segments.
            trackIds (list): Original track indices.
            mmsis (list): MMSI numbers of vessels.
        """

        labels = []
        lengths = []
        trackIds = []
        mmsis = []
        with torch.no_grad():
            for index in self.indicies:
                with open(self.datapath, "rb") as file:
                    file.seek(index)
                    track = pickle.load(file)
                    typeName = convertShipTypeToName(str(track["shiptype"]))

                    if typeName is not np.nan:
                        labels.append(np.where(typeName == self.classnames)[0][0])
                    else:
                        labels.append(-1)

                    if "trackID" in track:
                        trackIds.append(track["trackID"])
                    else:
                        mmsis.append(track["mmsi"])

                    lengths.append(track["track_length"])

        return (
            torch.tensor(labels),
            torch.tensor(lengths),
            torch.tensor(trackIds),
            torch.tensor(mmsis),
        )

    def getDataPoint(self, idx):

        index = self.indicies[idx]

        with open(self.datapath, "rb") as file:
            file.seek(index)
            track = pickle.load(file)

        return pd.DataFrame(track)

    def reconstruct(self, encodedTrack, binedges):
        """
        Reconstruct the original features from the encoded track using the inverse of the applied preprocessing.
        Args:
            encodedTrack (torch.Tensor): The encoded track tensor.
            binedges: The bin edges used for encoding (not used in this function but kept for compatibility).
        Returns:
            torch.Tensor: The reconstructed original features.
        """

        lat_edges, lon_edges, speed_edges, course_edges = binedges

        seq_len = encodedTrack.shape[0]

        lat_dim = len(lat_edges) - 1
        lon_dim = len(lon_edges) - 1
        speed_dim = len(speed_edges) - 1
        course_dim = len(course_edges) - 1

        recon = torch.zeros(seq_len, lat_dim + lon_dim + speed_dim + course_dim)
        for t in range(seq_len):
            lat_idx = torch.argmax(encodedTrack[t, 0:lat_dim])
            lon_idx = torch.argmax(encodedTrack[t, lat_dim : (lat_dim + lon_dim)])
            speed_idx = torch.argmax(
                encodedTrack[t, (lat_dim + lon_dim) : (lat_dim + lon_dim + speed_dim)]
            )
            course_idx = torch.argmax(
                encodedTrack[
                    t,
                    (lat_dim + lon_dim + speed_dim) : (lat_dim + lon_dim + speed_dim + course_dim),
                ]
            )

            recon[t, lat_idx] = 1
            recon[t, lat_dim + lon_idx] = 1
            recon[t, lat_dim + lon_dim + speed_idx] = 1
            recon[t, lat_dim + lon_dim + speed_dim + course_idx] = 1

        return recon


class DictAISDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        track_dict,
        ship_type_df,
        seq_len,
        train_preproc=None,
        preproc_method="standadize",
        known_labels=1,
        test_start_date="2022-01-04T00:00:00",
        test_end_date="2022-01-11T00:00:00",
    ):
        """
        Initialize DictAISDataset.
        Args:
            track_dict (dict): Dictionary with track data.
            ship_type_df (pd.DataFrame): DataFrame with ship type information.
            seq_len (int): Sequence length for training.
            train_preproc (tuple or None): Precomputed mean and std for normalization.
            preproc_method (str): 'standadize' or 'maxmin'.
            known_labels (int): Flag for known label handling (unused).
            test_start_date (str): Start date for test set filtering.
            test_end_date (str): End date for test set filtering.
        """
        self.track_dict = track_dict
        self.ship_type_df = ship_type_df
        self.maxLength = seq_len
        self.preproc_method = preproc_method
        self.train_preproc = train_preproc

        self.classnames, _ = classNames_new()

        # Create ship type lookup
        self.ship_type_lookup = {}
        for _, row in ship_type_df.iterrows():
            self.ship_type_lookup[row["mmsi"]] = row["General Type"]

        # Split into train/test based on timestamp
        from datetime import datetime

        test_start = datetime.fromisoformat(test_start_date.replace("T", " "))
        test_end = datetime.fromisoformat(test_end_date.replace("T", " "))

        self.train_keys = []
        self.test_keys = []

        for key, track in track_dict.items():
            # Get first timestamp to determine if this is train or test
            track_end_time = datetime.fromtimestamp(track["timestamp"].iloc[-1])
            if test_start <= track_end_time <= test_end:
                self.test_keys.append(key)
            elif track_end_time < test_start:
                self.train_keys.append(key)
            else:
                continue

        # Select which keys to use
        if train_preproc is None:
            self.keys = self.train_keys
        else:
            self.keys = self.test_keys

        # Extract segments and create dataset
        self.data, self.lookupidx = self.extractSegments()
        self.datasetN = len(self.data)
        self.datadim = 5

        self.labels, self.lengths, self.mmsis, self.outlier = self.getLabels()
        self.known_labels = (self.labels != -1).tolist()
        self.known_labels = [int(val) for val in self.known_labels]

        # Create params for compatibility
        from Config import config_Svalbard

        self.params = {
            "minTrackLength": min([len(track["lat"]) for track in track_dict.values()]),
            "maxTrackLength": max([len(track["lat"]) for track in track_dict.values()]),
            "binedges": (
                config_Svalbard.LAT_EDGES,
                config_Svalbard.LON_EDGES,
                config_Svalbard.SOG_EDGES,
                config_Svalbard.COG_EDGES,
            ),
        }

        if self.train_preproc is None:
            if self.preproc_method == "standadize":
                self.train_preproc = self.computeMeanStd()
            elif self.preproc_method == "maxmin":
                self.train_preproc = self.computeMinMax()

        if self.preproc_method == "standadize":
            self.mean, self.std = self.train_preproc
        elif self.preproc_method == "maxmin":
            self.mins, self.maxs = self.train_preproc

        self.track_dict = None

    def __len__(self):
        """Return the number of sequence segments in the dataset."""
        return self.datasetN

    def __getitem__(self, idx):
        """
        Retrieve the idx-th data segment.
        Returns tuple: (mmsi, timestamps, label, known_label, length, inputs, targets, inputs_reversed).
        """
        index = self.lookupidx[idx]
        mmsi = self.mmsis[index]
        label = self.labels[index]
        known_label = self.known_labels[index]
        timestamps = self.data[idx][:, 0]
        length = self.data[idx].shape[0]

        targets = torch.tensor(self.data[idx][:, 1:], dtype=torch.float)
        course = torch.cat(
            [
                torch.sin(torch.deg2rad(targets[:, 3])).unsqueeze(1),
                torch.cos(torch.deg2rad(targets[:, 3])).unsqueeze(1),
            ],
            dim=1,
        )

        if self.preproc_method == "standadize":
            inputs = torch.cat([targets[:, :3], course], dim=1)
            inputs = (inputs - self.mean) / self.std
        elif self.preproc_method == "maxmin":
            inputs = 2 * (targets[:, :3] - self.mins) / (self.maxs - self.mins) - 1
            inputs = torch.cat([inputs, course], dim=1)

        inputs_reversed = torch.flip(inputs, dims=[0])

        return (
            mmsi,
            timestamps,
            label,
            known_label,
            torch.tensor(length, dtype=torch.long),
            inputs,
            targets,
            inputs_reversed,
        )

    def extractSegments(self):
        """
        Extract sequence segments from raw track indices.
        Returns:
            data (list of np.ndarray): List of [timestamp, lat, lon, speed, course] arrays for segments.
            indicies (list of int): Corresponding indices mapping back to original tracks.
        """
        data = []
        indices = []

        for j, key in enumerate(self.keys):
            track = self.track_dict[key]

            # Handle missing course values
            course_values = [c if c is not None else 0.0 for c in track["course"]]

            # Create numpy array with [timestamp, lat, lon, speed, course]
            track_data = np.column_stack(
                [track["timestamp"], track["lat"], track["lon"], track["speed"], course_values]
            )

            track_length = len(track["lat"])

            if track_length <= self.maxLength:
                data.append(track_data)
                indices.append(j)
            else:
                # Create segments
                for i in range(track_length - self.maxLength + 1):
                    segment = track_data[i : (i + self.maxLength), :]
                    data.append(segment)
                    indices.append(j)

        return data, indices

    def computeMeanStd(self):
        """
        Compute mean and standard deviation for each feature across all segments.
        Uses Welford's online algorithm for numerical stability.
        Returns:
            mean (torch.Tensor): Mean vector [lat, lon, speed, course_sin, course_cos].
            std (torch.Tensor): Standard deviation vector.
        """

        # This function now runs over the combined self.data in memory
        # (Re-implementing your logic here for clarity)
        def update(existingAggregate, newValue):
            (count, mean, M2) = existingAggregate
            count += 1
            delta = newValue - mean
            mean += delta / count
            delta2 = newValue - mean
            M2 += delta * delta2
            return (count, mean, M2)

        def finalize(existingAggregate):
            (count, mean, M2) = existingAggregate
            return (mean, (M2 / count) ** 0.5) if count >= 2 else (float("nan"), float("nan"))

        aggs = [(0, 0.0, 0.0) for _ in range(5)]  # lat, lon, speed, sin, cos
        for key in self.keys:
            track = self.track_dict[key]
            course_values = [c if c is not None else 0.0 for c in track["course"]]

            for i in range(len(track["lat"])):
                lat, lon, speed = track["lat"][i], track["lon"][i], track["speed"][i]
                course_rad = np.deg2rad(course_values[i])
                sin_course, cos_course = np.sin(course_rad), np.cos(course_rad)

                values = [lat, lon, speed, sin_course, cos_course]
                for v_idx, val in enumerate(values):
                    aggs[v_idx] = update(aggs[v_idx], val)

        means, stds = [], []
        for agg in aggs:
            mean, std = finalize(agg)
            means.append(mean)
            stds.append(std)

        return torch.tensor(means, dtype=torch.float), torch.tensor(stds, dtype=torch.float)

    def computeMinMax(self):
        """
        Compute min and max values for lat, lon, speed features for scaling.
        Returns:
            mins (np.ndarray): Minimum values [lat_min, lon_min, speed_min].
            maxs (np.ndarray): Maximum values [lat_max, lon_max, speed_max].
        """
        mins = np.ones(3) * np.inf  # lat, lon, speed
        maxs = np.ones(3) * -np.inf

        for key in self.keys:
            track = self.track_dict[key]
            track_mins = [min(track["lat"]), min(track["lon"]), min(track["speed"])]
            track_maxs = [max(track["lat"]), max(track["lon"]), max(track["speed"])]

            mins = np.minimum(mins, track_mins)
            maxs = np.maximum(maxs, track_maxs)

        return torch.tensor(mins, dtype=torch.float), torch.tensor(maxs, dtype=torch.float)

    def getLabels(self):
        """
        Retrieve labels, track lengths, and MMSIs for all segments.
        Returns:
            labels (np.ndarray): Numeric label for each segment.
            lengths (np.ndarray): Sequence lengths of segments.
            trackIds (list): Original track indices.
            mmsis (list): MMSI numbers of vessels.
        """
        labels = []
        lengths = []
        mmsis = []
        outliers = []

        for key in self.keys:
            track = self.track_dict[key]
            mmsi = track["mmsi"]
            outlier = track["anomaly_label"]

            general_type = self.ship_type_lookup.get(mmsi, "Other")
            type_name = convertGeneralTypeToName(general_type)

            if type_name in self.classnames:
                label = np.where(self.classnames == type_name)[0][0]
            else:
                label = -1

            labels.append(label)
            lengths.append(track["track_length"])
            mmsis.append(mmsi)
            outliers.append(outlier)

        return (
            torch.tensor(labels),
            torch.tensor(lengths),
            torch.tensor(mmsis),
            torch.tensor(outliers),
        )

    def getDataPoint(self, idx):
        index = self.indicies[idx]

        with open(self.datapath, "rb") as file:
            file.seek(index)
            track = pickle.load(file)

        return pd.DataFrame(track)

    def reconstruct(self, encodedTrack, binedges):
        """
        Reconstruct the original features from the encoded track using the inverse of the applied preprocessing.
        Args:
            encodedTrack (torch.Tensor): The encoded track tensor.
            binedges: The bin edges used for encoding (not used in this function but kept for compatibility).
        Returns:
            torch.Tensor: The reconstructed original features.
        """
        if self.preproc_method == "maxmin":
            tmp = (self.maxs - self.mins) * (encodedTrack[:, :3] + 1) / 2 + self.mins
            course = torch.rad2deg(torch.atan2(encodedTrack[:, 3], encodedTrack[:, 4])).unsqueeze(
                1
            )
            course[course < 0] = course[course < 0] + 360
            recon = torch.cat([tmp, course], dim=1)
        elif self.preproc_method == "standadize":
            tmp = encodedTrack * self.std + self.mean
            course = torch.rad2deg(torch.atan2(tmp[:, 3], tmp[:, 4])).unsqueeze(1)
            course[course < 0] = course[course < 0] + 360
            recon = torch.cat([tmp[:, :3], course], dim=1)

        return recon


class DictAISDataset_discrete(torch.utils.data.Dataset):
    def __init__(
        self,
        track_dict,
        ship_type_df,
        train_mean=None,
        known_labels=1,
        test_start_date="2022-01-04T00:00:00",
        test_end_date="2022-01-11T00:00:00",
    ):
        """
        Initialize DictAISDataset_discrete.
        Args:
            track_dict (dict): Dictionary with track data.
            ship_type_df (pd.DataFrame): DataFrame with ship type information.
            train_mean (torch.Tensor or None): Precomputed mean for normalization.
            known_labels (int): Flag for known label handling (unused).
            test_start_date (str): Start date for test set filtering.
            test_end_date (str): End date for test set filtering.
        """
        self.track_dict = track_dict
        self.ship_type_df = ship_type_df

        self.classnames, _ = classNames_new()

        # Create ship type lookup
        self.ship_type_lookup = {}
        for _, row in ship_type_df.iterrows():
            self.ship_type_lookup[row["mmsi"]] = row["General Type"]

        # Split into train/test based on timestamp
        from datetime import datetime

        test_start = datetime.fromisoformat(test_start_date.replace("T", " "))
        test_end = datetime.fromisoformat(test_end_date.replace("T", " "))

        self.train_keys = []
        self.test_keys = []
        self.outliers = []

        for key, track in track_dict.items():
            # Get first timestamp to determine if this is train or test
            track_end_time = datetime.fromtimestamp(track["timestamp"].iloc[-1])
            if test_start <= track_end_time <= test_end:
                self.test_keys.append(key)
                self.outliers.append(track["anomaly_label"])
            elif track_end_time < test_start:
                self.train_keys.append(key)
            else:
                continue

        # Select which keys to use
        if train_mean is None:
            self.keys = self.train_keys
        else:
            self.keys = self.test_keys

        self.datasetN = len(self.keys)

        # Create binedges
        from Config import config_Svalbard

        self.binedges = (
            config_Svalbard.LAT_EDGES,
            config_Svalbard.LON_EDGES,
            config_Svalbard.SOG_EDGES,
            config_Svalbard.COG_EDGES,
        )
        lat_edges, lon_edges, speed_edges, course_edges = self.binedges
        self.datadim = len(lat_edges) + len(lon_edges) + len(speed_edges) + len(course_edges) - 4

        self.labels, self.lengths, self.mmsis = self.getLabels()
        self.maxLength = torch.max(self.lengths)
        self.temporalMask = (
            torch.arange(self.maxLength, device="cpu")[:, None] < self.lengths[None, :]
        )

        self.known_labels = (self.labels != -1).tolist()
        self.known_labels = [int(val) for val in self.known_labels]

        # Create params for compatibility
        self.params = {
            "minTrackLength": min([len(track["lat"]) for track in track_dict.values()]),
            "maxTrackLength": max([len(track["lat"]) for track in track_dict.values()]),
            "binedges": self.binedges,
        }

        if train_mean is None:
            self.mean = self.computeMean()
        else:
            self.mean = train_mean

    def __len__(self):
        return self.datasetN

    def __getitem__(self, idx):
        key = self.keys[idx]
        track = self.track_dict[key]

        # Create DataFrame for FourHotEncode
        course_values = [c if c is not None else 0.0 for c in track["course"]]
        track_df = pd.DataFrame(
            {
                "lat": track["lat"],
                "lon": track["lon"],
                "speed": track["speed"],
                "course": course_values,
            }
        )

        encodedTrack = FourHotEncode(track_df, self.binedges)

        # Get label
        mmsi = track["mmsi"]
        general_type = self.ship_type_lookup.get(mmsi, "Other")
        type_name = convertGeneralTypeToName(general_type)

        if type_name in self.classnames:
            label = np.where(self.classnames == type_name)[0][0]
        else:
            label = -1

        targets = torch.tensor(encodedTrack, dtype=torch.float)
        inputs = targets - self.mean
        inputs_reversed = torch.flip(inputs, dims=[0])
        known_label = self.known_labels[idx]
        length = track["track_length"]

        return (
            torch.tensor(track["mmsi"]),
            np.array(track["timestamp"]),
            torch.tensor(label),
            torch.tensor(known_label),
            torch.tensor(length, dtype=torch.long),
            inputs,
            targets,
            inputs_reversed,
        )

    def computeMean(self):
        """
        Compute the mean encoding for each feature across all segments.
        Returns:
            torch.Tensor: Mean encoding vector.
        """

        sum_all = np.zeros(self.datadim)
        total_updates = 0

        for key in self.keys:
            track = self.track_dict[key]
            course_values = [c if c is not None else 0.0 for c in track["course"]]
            track_df = pd.DataFrame(
                {
                    "lat": track["lat"],
                    "lon": track["lon"],
                    "speed": track["speed"],
                    "course": course_values,
                }
            )

            encodedTrack = FourHotEncode(track_df, self.binedges)
            sum_all += np.sum(encodedTrack, axis=0)
            total_updates += track["track_length"]

        mean = sum_all / total_updates
        return torch.tensor(mean, dtype=torch.float)

    def getLabels(self):
        """
        Retrieve labels, track lengths, and MMSIs for all segments.
        Returns:
            labels (np.ndarray): Numeric label for each segment.
            lengths (np.ndarray): Sequence lengths of segments.
            trackIds (list): Original track indices.
            mmsis (list): MMSI numbers of vessels.
        """
        labels = []
        lengths = []
        mmsis = []

        for key in self.keys:
            track = self.track_dict[key]
            mmsi = track["mmsi"]

            general_type = self.ship_type_lookup.get(mmsi, "Other")
            type_name = convertGeneralTypeToName(general_type)

            if type_name in self.classnames:
                label = np.where(self.classnames == type_name)[0][0]
            else:
                label = -1

            labels.append(label)
            lengths.append(track["track_length"])
            mmsis.append(mmsi)

        return torch.tensor(labels), torch.tensor(lengths), torch.tensor(mmsis)

    def reconstruct(self, encodedTrack, binedges):
        """
        Reconstruct the original features from the encoded track using the inverse of the applied preprocessing.
        Args:
            encodedTrack (torch.Tensor): The encoded track tensor.
            binedges: The bin edges used for encoding (not used in this function but kept for compatibility).
        Returns:
            torch.Tensor: The reconstructed original features.
        """
        if self.preproc_method == "maxmin":
            tmp = (self.maxs - self.mins) * (encodedTrack[:, :3] + 1) / 2 + self.mins
            course = torch.rad2deg(torch.atan2(encodedTrack[:, 3], encodedTrack[:, 4])).unsqueeze(
                1
            )
            course[course < 0] = course[course < 0] + 360
            recon = torch.cat([tmp, course], dim=1)
        elif self.preproc_method == "standadize":
            tmp = encodedTrack * self.std + self.mean
            course = torch.rad2deg(torch.atan2(tmp[:, 3], tmp[:, 4])).unsqueeze(1)
            course[course < 0] = course[course < 0] + 360
            recon = torch.cat([tmp[:, :3], course], dim=1)

        return recon


class AISDataset_latlon(torch.utils.data.Dataset):
    def __init__(
        self,
        infoPath,
        seq_len,
        pred_len,
        train_meanstd=None,
        known_labels=1,
        predictor=False,
        combined=False,
    ):
        self.Infopath = infoPath
        self.maxLength = seq_len
        self.predictionLength = pred_len
        self.predictor = predictor

        self.classnames, _ = classNames()

        with open(self.Infopath, "rb") as f:
            self.params = pickle.load(f)

        if combined:
            self.indicies = self.params["indicies"]
        elif train_meanstd == None:
            self.indicies = self.params["trainIndicies"]
        else:
            self.indicies = self.params["testIndicies"]

        self.datapath = self.params["dataFileName"]
        self.data, self.lookupidx = self.extractSegments()

        self.datasetN = len(self.data)
        self.datadim = 2

        self.labels, self.lengths, self.trackIds, self.mmsis = self.getLabels()

        self.known_labels = (self.labels != -1).tolist()
        self.known_labels = [int(val) for val in self.known_labels]

        if train_meanstd == None:
            self.mean, self.std = self.computeMeanStd()
        else:
            self.mean, self.std = train_meanstd

    def __len__(self):
        return self.datasetN

    def __getitem__(self, idx):

        index = self.lookupidx[idx]
        mmsi = self.mmsis[index]
        label = self.labels[index]
        known_label = self.known_labels[index]
        timestamps = self.data[idx][:, 0]
        length = self.data[idx].shape[0]

        if self.predictor:
            # length = int(length / 2)
            length = length - self.predictionLength
            targets = torch.tensor(self.data[idx][length:, 1:], dtype=torch.float)
            targets = (targets - self.mean) / self.std
            inputs = torch.tensor(self.data[idx][:length, 1:], dtype=torch.float)
            inputs = (inputs - self.mean) / self.std
        else:
            targets = torch.tensor(self.data[idx][:, 1:], dtype=torch.float)
            inputs = (targets - self.mean) / self.std

        inputs_reversed = torch.flip(inputs, dims=[0])

        return (
            mmsi,
            timestamps,
            label,
            known_label,
            torch.tensor(length, dtype=torch.long),
            inputs,
            targets,
            inputs_reversed,
        )

    def extractSegments(self):
        """
        Extract sequence segments from raw track indices.
        Returns:
            data (list of np.ndarray): List of [timestamp, lat, lon, speed, course] arrays for segments.
            indicies (list of int): Corresponding indices mapping back to original tracks.
        """

        data = []
        indicies = []
        for j, index in enumerate(self.indicies):
            with open(self.datapath, "rb") as file:
                file.seek(index)
                track = pickle.load(file)

            tmpdf = pd.DataFrame(track)
            tmp = tmpdf[["timestamp", "lat", "lon"]].to_numpy()

            # if track['track_length']<=self.maxLength:
            #    data.append(tmp)
            #    indicies.append(j)
            if track["track_length"] >= self.maxLength:
                tmp = [
                    tmp[i : (i + self.maxLength), :]
                    for i in range(0, track["track_length"] - self.maxLength, 10)
                ]
                data.extend(tmp)
                indicies.extend([j] * len(tmp))
            elif track["track_length"] > self.predictionLength:
                data.append(tmp)
                indicies.append(j)

        # data = np.concatenate(data, axis = 0)

        return data, indicies

    def computeMeanStd(self):
        """
        Compute mean and standard deviation for latitude and longitude features.
        Returns:
            tuple: (mean, std) for latitude and longitude.
        """

        # For a new value newValue, compute the new count, new mean, the new M2.
        # mean accumulates the mean of the entire dataset
        # M2 aggregates the squared distance from the mean
        # count aggregates the number of samples seen so far
        def update(existingAggregate, newValue):
            (count, mean, M2) = existingAggregate
            count += 1
            delta = newValue - mean
            mean += delta / count
            delta2 = newValue - mean
            M2 += delta * delta2
            return (count, mean, M2)

        # Retrieve the mean, variance and sample variance from an aggregate
        def finalize(existingAggregate):
            (count, mean, M2) = existingAggregate
            if count < 2:
                return float("nan")
            else:
                (mean, variance, sampleVariance) = (mean, M2 / count, M2 / (count - 1))
                return (mean, variance, sampleVariance)

        lat_calc = (0, 0, 0)
        lon_calc = (0, 0, 0)
        for track in self.data:
            for i in range(track.shape[0]):
                lat_calc = update(lat_calc, track[i, 1])
                lon_calc = update(lon_calc, track[i, 2])

        (lat_mean, lat_var, _) = finalize(lat_calc)
        (lon_mean, lon_var, _) = finalize(lon_calc)

        return torch.tensor([lat_mean, lon_mean], dtype=torch.float), torch.sqrt(
            torch.tensor([lat_var, lon_var], dtype=torch.float)
        )

    def getLabels(self):
        """
        Retrieve labels, track lengths, and MMSIs for all segments.
        Returns:
            labels (np.ndarray): Numeric label for each segment.
            lengths (np.ndarray): Sequence lengths of segments.
            trackIds (list): Original track indices.
            mmsis (list): MMSI numbers of vessels.
        """

        labels = []
        lengths = []
        trackIds = []
        mmsis = []
        with torch.no_grad():
            for index in self.indicies:
                with open(self.datapath, "rb") as file:
                    file.seek(index)
                    track = pickle.load(file)
                    typeName = convertShipTypeToName(str(track["shiptype"]))

                    if typeName is not np.nan:
                        labels.append(np.where(typeName == self.classnames)[0][0])
                    else:
                        labels.append(-1)

                    if "trackID" in track:
                        trackIds.append(track["trackID"])
                    else:
                        mmsis.append(track["mmsi"])

                    lengths.append(track["track_length"])

        return (
            torch.tensor(labels),
            torch.tensor(lengths),
            torch.tensor(trackIds),
            torch.tensor(mmsis),
        )

    def getDataPoint(self, idx):

        index = self.indicies[idx]

        with open(self.datapath, "rb") as file:
            file.seek(index)
            track = pickle.load(file)

        return pd.DataFrame(track)

    def reconstruct(self, encodedTrack, binedges):
        return encodedTrack * self.std + self.mean
