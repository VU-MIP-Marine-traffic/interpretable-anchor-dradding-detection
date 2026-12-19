"""Preprocessing utilities for ship trajectory datasets."""

import datetime
import os
import pickle
from glob import glob
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from tqdm import tqdm

# Custom modules
from SEAuAIS.helper_functions import min_len_track


def _filter_by_day_month_range(
    track_timestamps: List[float] | np.ndarray,
    period_of_interest_start: datetime.datetime,
    period_of_interest_end: datetime.datetime,
    period_months: int = 3,
    ratio_before_after: List[float] | Tuple[float, float] = [2 / 3, 1 / 3],
    from_year: int = 1900,
) -> np.ndarray:
    """
    Filters timestamps based on a specified day-month range, ignoring the year.

    Args:
        track_timestamps (list): List of timestamps to filter.
        period_of_interest_start (datetime.datetime): Start of the period of interest.
        period_of_interest_end (datetime.datetime): End of the period of interest.
        period_months (int, optional): Number of months to consider for the range. Defaults to 3.
        ratio_before_after (list, optional): Ratio to split the period before and after the date of interest. Defaults to [2/3, 1/3].
        from_year (int, optional): Minimum year for timestamps to be considered. Defaults to 1900.

    Returns:
        numpy.ndarray: Indices of timestamps that fall within the specified day-month range.
    """
    date_of_interest = (
        period_of_interest_start + (period_of_interest_end - period_of_interest_start) / 2
    )
    print(from_year)
    # Calculate start and end dates based on the day and month
    # Calculate adjusted start and end day-months
    adjusted_start_date = date_of_interest - datetime.timedelta(
        days=int(30 * period_months * ratio_before_after[0])
    )
    adjusted_end_date = date_of_interest + datetime.timedelta(
        days=int(30 * period_months * ratio_before_after[1])
    )

    # Extract day and month as boundaries, ignoring year
    start_month_day = (adjusted_start_date.month, adjusted_start_date.day)
    end_month_day = (adjusted_end_date.month, adjusted_end_date.day)

    # Ensure track_timestamps is a numpy array of floats/integers
    track_timestamps = np.array(track_timestamps, dtype=np.float64)

    # Filter timestamps based on day-month range, independent of the year
    mask = []
    for ts in track_timestamps:
        ts_date = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
        ts_month_day = (ts_date.month, ts_date.day)

        # Exclude timestamps within the test period

        if (period_of_interest_start <= ts_date <= period_of_interest_end) or (
            ts_date.year < from_year
        ):
            mask.append(False)
        # Check if the timestamp falls within the start and end month-day range
        elif ts_date < period_of_interest_start:
            if start_month_day <= end_month_day:
                # Normal range (e.g., Jan to Mar)
                in_range = start_month_day <= ts_month_day <= end_month_day
            else:
                # Year-spanning range (e.g., Dec to Mar)
                in_range = start_month_day <= ts_month_day or ts_month_day <= end_month_day

            mask.append(in_range)
        else:
            mask.append(False)

    indices = np.where(mask)[0]

    print(f"Train set contains: {len(indices)} observations.")
    return indices


def _process_trajectory(
    track_id: int,
    trajectory: pd.DataFrame,
    n_features: int,
    df_ships: pd.DataFrame,
    pred_len: int = 0,
) -> Tuple[np.ndarray, str, int, int, List[float]]:
    """
    Processes a ship's trajectory data to extract relevant features and metadata.

    Args:
        track_id: Identifier for the trajectory track.
        trajectory: DataFrame containing trajectory data with columns for latitude,
            longitude, speed, course, timestamp, mmsi, and anomaly label.
        n_features: Number of features to extract from the trajectory data.
        df_ships: DataFrame containing ship information, indexed by mmsi.
        pred_len: Optional; number of future time steps to exclude from processing.

    Returns:
        A tuple containing:
        - coords: Numpy array of extracted features based on n_features.
        - shiptype: Type of the ship as a string, or "NaN" if unavailable.
        - mmsi: Maritime Mobile Service Identity of the ship.
        - anomaly_label: Anomaly label associated with the trajectory.
        - time_range: List containing the start and end timestamps of the trajectory.
    """
    lat, lon = trajectory["lat"], trajectory["lon"]
    speed, course = trajectory["speed"], trajectory["course"]
    time, mmsi = trajectory["timestamp"], trajectory["mmsi"]
    anomaly_label = trajectory["anomaly_label"]

    time_start = time.iloc[0]
    time_end = time.iloc[-1 - pred_len]

    # Fill the coordinate array
    if n_features == 5:
        course_rad = np.deg2rad(course)
        course_cos, course_sin = np.cos(course_rad), np.sin(course_rad)
        coords = np.stack(
            [lat, lon, speed, course_cos, course_sin], axis=-1
        )  # Changed to return coords
    elif n_features == 4:
        coords = np.stack([lat, lon, speed, course], axis=-1)  # Changed to return coords
    elif n_features == 2:
        coords = np.stack([lat, lon], axis=-1)  # Changed to return coords
    elif n_features == 1:
        coords = np.expand_dims(course, axis=-1)  # Changed to return coords

    ship_info = df_ships[df_ships["mmsi"] == mmsi]["General Type"]
    shiptype = (
        ship_info.item()
        if not ship_info.isna().item() and not ship_info.isnull().item()
        else "NaN"
    )
    return coords, shiptype, mmsi, anomaly_label, [time_start, time_end]


def preproc_func(
    folder_path: str, config: Dict[str, Any], period: bool = False, from_year: Optional[int] = None
) -> Tuple[Dict[str, torch.Tensor | np.ndarray], List[object]]:
    """
    Preprocesses trajectory data for machine learning models by filtering, padding,
    and standardizing the input data, and splitting it into training and test sets.

    Parameters
    ----------
    folder_path : str
        Path to the folder containing trajectory data files.
    config : dict
        Configuration dictionary containing preprocessing parameters such as
        'n_features', 'preproc_mode', 'min_length', 'test_start_date_string',
        'test_end_date_string', 'pred_len', 'window_in_months', and 'ratio_before_after'.
    period : bool, optional
        If True, filters data based on a specified period. Defaults to False.
    from_year : int, optional
        Minimum year for timestamps to be considered when filtering by period.
        Defaults to None.

    Returns
    -------
    preproc_data : dict
        Dictionary containing preprocessed training and test data, including
        features and labels.
    category_mapping : list
        List containing a category mapping dictionary and lists of training means
        and standard deviations for each feature.
    """

    # Loading data configurations
    n_features = config["n_features"]
    preproc_mode = config["preproc_mode"]
    min_length = config["min_length"]

    # Define the date in YYYY-MM-DD format
    test_start_date_string = config["test_start_date_string"]
    test_end_date_string = config["test_end_date_string"]

    # Convert the string to a datetime object
    # Config dates are interpreted as UTC (the AIS data is in UTC)
    test_start_date_string = datetime.datetime.strptime(
        test_start_date_string, "%Y-%m-%dT%H:%M:%S"
    ).replace(tzinfo=datetime.timezone.utc)
    test_end_date_string = datetime.datetime.strptime(
        test_end_date_string, "%Y-%m-%dT%H:%M:%S"
    ).replace(tzinfo=datetime.timezone.utc)

    # Convert the datetime object to a Unix timestamp (UTC)
    test_start_time = test_start_date_string.timestamp()
    test_end_time = test_end_date_string.timestamp()

    # Original data
    print("Loading data")
    all_trajectories = pd.read_pickle(os.path.join(folder_path, "formatted_trajectories.pkl"))
    df_ships = pd.read_json(os.path.join(folder_path, "df_ships.json"))

    # Clean tracks to a minimum length
    print(f"Cleaning track to minimum length {min_length}")
    all_trajectories = min_len_track(all_trajectories, min_length)

    # Finding the longest track length
    print("Finding max track length")
    max_length = max(trajectory["track_length"] for trajectory in all_trajectories.values())
    # config["seq_len"] = max_length
    pred_len = config["pred_len"]

    # Include padding.
    # Padding all sequences to same length.
    padding_value = 0
    cords = np.ones([len(all_trajectories), max_length, n_features])
    cords = cords * padding_value
    track_start_time = []
    track_end_time = []

    y = []
    y_mmsi = []
    y_time = []
    y_anomaly = []

    # Parallel processing
    # Deffault to use all cores
    results = Parallel(n_jobs=-1)(
        delayed(_process_trajectory)(track_id, trajectory, n_features, df_ships, pred_len)
        for track_id, (_, trajectory) in enumerate(
            tqdm(all_trajectories.items(), desc="Processing trajectories")
        )
    )

    # Combine results
    for track_id, (coords, shiptype, mmsi, anomaly_label, time_range) in enumerate(results):
        len_coords = coords.shape[0]
        cords[track_id, : len_coords - pred_len, :] = coords[: len_coords - pred_len]
        if pred_len > 0:
            cords[track_id, -pred_len:, :] = coords[-pred_len:]
        y.append(shiptype)
        y_mmsi.append(mmsi)
        y_anomaly.append(anomaly_label)
        y_time.append(time_range)
        track_start_time.append(time_range[0])
        track_end_time.append(time_range[1])

    track_start_time = np.array(track_start_time)
    track_end_time = np.array(track_end_time)

    # Including the special category in the service category
    y = np.array(y)
    combine_temp = True
    if combine_temp:
        print("Combining NaN to Other and Recreational to Passenger")
        mask = y == "NaN"
        y[mask] = "Other"
        mask = y == "Recreational"
        y[mask] = "Passenger"

    # Turn the categories from original ship categories into [0,1,2,3...]
    # Numpy array of categorical features
    categorical_features = np.array(y)

    # Get unique categories and sort them
    unique_categories = np.unique(categorical_features)
    unique_categories.sort()

    # Create a mapping dictionary
    category_mapping = {category: index for index, category in enumerate(unique_categories)}

    # Map categories to their new integer values
    y = np.array([category_mapping[category] for category in categorical_features])

    if period:
        from_year = 1900 if from_year is None else from_year
        mask_train = _filter_by_day_month_range(
            track_end_time,
            test_start_date_string,
            test_end_date_string,
            period_months=config["window_in_months"],
            ratio_before_after=config["ratio_before_after"],
            from_year=from_year,
        )
    else:
        mask_train = np.where(track_end_time < test_start_time)[0]

    # The tracks after the date 2022-01-01
    mask_test = np.where(
        (track_start_time >= test_start_time) & (track_end_time <= test_end_time)
    )[0]

    train_means, train_stds = [], []

    # Standardization
    standardized_data_train = np.empty_like(cords[mask_train])
    standardized_data_test = np.empty_like(cords[mask_test])
    for i_feature in range(n_features):
        train_data = cords[mask_train, :, i_feature]
        test_data = cords[mask_test, :, i_feature]
        # Masks to identify non-missing values
        nonmisssing_mask_train = train_data != padding_value
        nonmisssing_mask_test = test_data != padding_value
        # Compute the mean and standard deviation of non-missing training values
        train_mean = train_data[nonmisssing_mask_train].mean(axis=0)
        train_std = train_data[nonmisssing_mask_train].std(axis=0)

        # Standardize values
        standardized_data_feature_train = (train_data - train_mean) / train_std
        standardized_data_feature_test = (test_data - train_mean) / train_std
        # Impute padding value for missing values
        standardized_data_feature_train[~nonmisssing_mask_train] = padding_value
        standardized_data_train[:, :, i_feature] = standardized_data_feature_train
        standardized_data_feature_test[~nonmisssing_mask_test] = padding_value
        standardized_data_test[:, :, i_feature] = standardized_data_feature_test

        # Saving for future use
        train_means.append(train_mean)
        train_stds.append(train_std)

    if preproc_mode == "tensor":  # Keep the tensor structure of the arrays
        cords_train = standardized_data_train
        cords_test = standardized_data_test
    if preproc_mode == "flat":  # Flatten the arrays
        dim1_train = standardized_data_train.shape[0]
        dim1_test = standardized_data_test.shape[0]
        dim2 = standardized_data_train.shape[1]
        dim3 = standardized_data_train.shape[2]
        cords_train = standardized_data_train.reshape(dim1_train, dim2 * dim3)
        cords_test = standardized_data_test.reshape(dim1_test, dim2 * dim3)

    print(
        f'Test set is data from {config["test_start_date_string"]} - {config["test_end_date_string"]}'
    )

    X_train = torch.tensor(cords_train, dtype=torch.float32)
    X_test = torch.tensor(cords_test, dtype=torch.float32)

    y_train = torch.tensor(y[mask_train], dtype=torch.float32).long()
    y_test = torch.tensor(y[mask_test], dtype=torch.float32).long()
    y_mmsi_train = np.array(y_mmsi)[mask_train]
    y_time_train = np.array(y_time)[mask_train]
    y_mmsi_test = np.array(y_mmsi)[mask_test]
    y_time_test = np.array(y_time)[mask_test]

    # there are no labels for train data
    y_anomaly = np.array(y_anomaly)[mask_test]

    preproc_data = {
        "X_train": X_train,
        "y_train": y_train,
        "y_mmsi_train": y_mmsi_train,
        "y_time_train": y_time_train,
        "mask_train": mask_train,
        "X_test": X_test,
        "y_test": y_test,
        "y_mmsi_test": y_mmsi_test,
        "y_time_test": y_time_test,
        "y_anomaly": y_anomaly,
        "mask_test": mask_test,
    }

    return preproc_data, [category_mapping, train_means, train_stds]


def preproc_func_Bornholm(
    folder_path: str,
    config: Dict[str, Any],
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> Tuple[Dict[str, torch.Tensor | np.ndarray], List[object]]:
    """
    Function for preprocessing the trajectories.
    change path.

    Parameters
    ----------
    all_trajectories : 'dictionary'
        Input trajectories to preprocess.

    n_features : 'int'
        Desired number of features to process. Options 1,2,3,4 were 4 includes all available data.

    preproc_mode : 'string'
        The type of preprocessing. Options 'tensor' or 'flat'.
        'tensor' keeps the original tensor shape [N,seq_len,n_features]
        'flat' flattens the array to shape [N, seq_len * n_features]

    Returns
    ---------
    preproc_data : 'dictionary'
        The preprocessed data

    category_mapping ' dictionary'
        A category dictionary for mapping input classes from to strings to integers.
        I.e. Commercial vessels are category 0, fishing vessels category 1 and so forth.
    """

    # Loading data configurations
    n_features = config["n_features"]
    preproc_mode = config["preproc_mode"]
    with_label = True if mean is not None else False

    # Original data
    print("Loading data")
    filenames = glob(os.path.join(folder_path, "datasetInfo*_120.pkl"))
    filenames = [
        f for f in filenames if "CarDivFisHigMilOthPasPilPleSaiTan" not in os.path.basename(f)
    ]

    print(filenames)
    df_ships = pd.read_json(os.path.join(folder_path, "df_ships.json"))
    print("Done")

    # Include padding.
    # Padding all sequences to same length.
    padding_value = 0

    def process_index(datapath, index):
        with open(datapath, "rb") as file:
            file.seek(index)
            track = pickle.load(file)

        tmpdf = pd.DataFrame(track)
        tmpdf["course"] = tmpdf["course"].fillna(value=0)

        data_tmp = np.array(tmpdf[["lat", "lon", "speed", "course"]].values)
        shiptype = df_ships[df_ships["mmsi"] == track["mmsi"]]["General Type"].item()
        mmsi = track["mmsi"]
        timestamps = np.array([min(tmpdf["timestamp"]), max(tmpdf["timestamp"])])

        return data_tmp, shiptype, mmsi, timestamps

    def readDataset(filenames, folder_path, with_label):
        all_data = []
        all_mmsis = []
        all_shiptypes = []
        all_timestamps = []
        all_anomalies = []
        for filename in tqdm(filenames, desc="Reading files"):
            with open(filename, "rb") as f:
                params = pickle.load(f)

            datapath = folder_path + params["dataFileName"].split("/")[-1]
            indicies = params["indicies"]

            N = len(indicies)

            data = np.zeros((N, 361, 4))
            mmsis = []
            shiptypes = []
            timestamps = []

            anomalies = np.zeros(N) if not with_label else params["outlierLabels"]

            results = Parallel(n_jobs=-1)(
                delayed(process_index)(datapath, index) for index in indicies
            )
            for i, (data_tmp, shiptype, mmsi, timestamp) in enumerate(results):
                # Insert data_tmp into the appropriate slice of the data array
                data[i, : data_tmp.shape[0], :] = data_tmp
                shiptypes.append(shiptype)
                mmsis.append(mmsi)
                timestamps.append(timestamp)

            all_data.append(data)
            all_shiptypes.extend(shiptypes)
            all_mmsis.extend(mmsis)
            all_timestamps.extend(timestamps)
            all_anomalies.extend(anomalies)

            print(np.unique(all_shiptypes))
        # Concatenate all data arrays along the first axis
        all_data = np.concatenate(all_data, axis=0)

        return (
            all_data,
            np.array(all_shiptypes),
            np.array(all_mmsis),
            np.array(all_timestamps),
            np.array(all_anomalies),
        )

    cords, y, y_mmsi, y_time, y_anomaly = readDataset(filenames, folder_path, with_label)

    # Grupping small classes together !!!!!
    combine_temp = True
    if combine_temp:
        print("Combining NaN to Other and Recreational to Passenger")
        mask = y == "NaN"
        y[mask] = "Other"
        mask = y == "Recreational"
        y[mask] = "Passenger"
    # !!!!!!!!!!!!!!!!!!!! #

    # Turn the categories from original ship categories into [0,1,2,3...]
    # Numpy array of categorical features
    categorical_features = np.array(y)

    # Get unique categories and sort them
    unique_categories = np.unique(categorical_features)
    unique_categories.sort()
    print(unique_categories)

    # Create a mapping dictionary
    category_mapping = {
        "Commercial": 0,
        "Fishing": 1,
        "Other": 2,
        "Passenger": 3,
        "Service": 4,
    }  # {category: index for index, category in enumerate(unique_categories)}

    # Map categories to their new integer values
    y = np.array([category_mapping[category] for category in categorical_features])

    means, stds = [], []

    # Standardization
    for i_feature in range(n_features):
        # Masks to identify non-missing values
        data = cords[:, :, i_feature]
        nonmisssing_mask = data != padding_value
        # Compute the mean and standard deviation of non-missing training values
        if with_label:
            train_mean = mean[i_feature]
            train_std = std[i_feature]
        else:
            train_mean = data[nonmisssing_mask].mean(axis=0)
            train_std = data[nonmisssing_mask].std(axis=0)

            # Standardize and handle missing values
        data[nonmisssing_mask] = (data[nonmisssing_mask] - train_mean) / train_std
        data[~nonmisssing_mask] = padding_value
        cords[:, :, i_feature] = data

        # Saving for future use
        means.append(train_mean)
        stds.append(train_std)

    # Preprocessing modes
    if preproc_mode == "flat":
        dim1, dim2, dim3 = cords.shape
        cords = cords.reshape(dim1, dim2 * dim3)

    # print(f'Now train and validation sets contain {len(all_trajectories_temp)}')
    # print(f'And test set contains {len(all_trajectories_test)}')
    # print(f'Meaning {len(all_trajectories)-len(all_trajectories_temp)-len(all_trajectories_test)} are not included in any set')

    X = torch.tensor(cords, dtype=torch.float32)

    y = torch.tensor(y, dtype=torch.float32).long()
    y_mmsi = np.array(y_mmsi)
    y_time = np.array(y_time)

    preproc_data = {"X": X, "y": y, "y_mmsi": y_mmsi, "y_time": y_time}
    if with_label:
        preproc_data["y_anomaly"] = np.array(y_anomaly)

    return preproc_data, [category_mapping, means, stds]
