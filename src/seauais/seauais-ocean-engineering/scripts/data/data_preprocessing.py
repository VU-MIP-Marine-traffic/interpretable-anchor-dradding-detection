"""
This script processes AIS data from JSON files to extract and merge the data into more efficient formats such as Parquet and Pickle.
The script includes functionality to concatenate multiple JSON files, process ship trajectories, and store ship information for a specified date range.

Functions:
    - main(input_filepath, output_filepath): Main function that drives the data processing workflow.

Usage:
    - The script reads configuration parameters such as input path, output path, start date, end date, and others from a JSON file ('config/data_config.json').
    - Processed data is saved in efficient formats to be used in further modeling or analysis steps.

Parameters:
    - input_filepath (str, optional): Path to the folder where the downloaded JSON data is saved.
    - output_filepath (str, optional): Path to the folder where processed data will be saved.
    - If the arguments are not provided, paths are taken from the configuration file.

Features:
    - Handles concatenation of multiple JSON files into a Pandas DataFrame.
    - Stores processed data in efficient formats (Parquet and Pickle) for later retrieval.
    - Processes trajectory data and stores information per MMSI (Maritime Mobile Service Identity).
    - Includes retrieval and storage of ship information.

Dependencies:
    - glob, pandas, json, tqdm, pathlib, os, click

"""

import glob
import json
import os
from pathlib import Path

import click
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

# Helper function
from data_utils.data_helper import (
    filter_ais_data,
    interactive_map_with_polygon,
    process_df_by_mmsi,
)


@click.command()
@click.argument(
    "data_config_path", default="config/data_config.json", type=click.Path(exists=True)
)
@click.argument("filter_with_plygon", default=True, type=bool)
def main(data_config_path: str, filter_with_plygon: bool):
    # Load configuration
    with open(data_config_path) as file:
        config = json.load(file)

    # Set default paths from configuration if not provided
    input_filepath = config["raw_path"]
    output_filepath = config["processed_path"]
    Path(output_filepath).mkdir(parents=True, exist_ok=True)  # Create folder if it doesn't exist.
    # Combine JSON files into a single DataFrame
    json_files = glob.glob(f"{input_filepath}/ais_data_*.json")
    data_frames = []

    print("Reading and accumulating JSON files...")

    def _read_json(file_path):
        with open(file_path) as file:
            data = json.load(file)
        data_section = data["data"]
        return pd.DataFrame(data_section)

    data_frames = Parallel(n_jobs=-1)(
        delayed(_read_json)(file_path) for file_path in tqdm(json_files)
    )

    # Concatenate all at once
    print("Concatenating JSON files to one df...")
    combined_df = pd.concat(data_frames, ignore_index=True)

    # Assuming that combined_df has 10 columns, assign the appropriate column names
    if combined_df.shape[1] == len(config["column_names"]):
        combined_df.columns = config["column_names"]
        print("Column names have been successfully updated.")
    else:
        print(
            "Error: Number of columns in the DataFrame does not match the provided column names."
        )

    # Start and end date of interest
    start_date = pd.Timestamp(config["start_date_string"].split("T")[0], tz="UTC")
    end_date = pd.Timestamp(config["end_date_string"].split("T")[0], tz="UTC")

    # # Filter AIS data based on date range
    if filter_with_plygon:
        infra_df = interactive_map_with_polygon(config)
        combined_df = filter_ais_data(combined_df, infra_df)
    # Process and save trajectories
    print("Processing AIS data for trajectories.")
    trajectories_by_mmsi = process_df_by_mmsi(
        combined_df, start_date, end_date, config["sample_rate"]
    )
    # pd.to_pickle(trajectories_by_mmsi, os.path.join(output_filepath, "trajectories_by_mmsi.p")) # Save processed trajectories if using larger dataset
    # print(f"Processed trajectories have been saved to 'trajectories_by_mmsi.p'.")
    # Format trajectories into a pickle file (formatted_trajectories.pkl)
    print('Saving formatted trajectory information to "formatted_trajectories.pkl"')
    all_trajectories = {}

    anomaly_conditions = {
        518998865: (1735120800.0, 1735144800.0), # EAGLE S
        229659000: (1737767400.0, 1737884700.0), # VEZHEN
        # 273418680: (1.64128968e09, 1.64176488e09),  # MELKART
        # 273550600: (1.64143056e09, 1.64164668e09),  # YAGRY
    }

    for mmsi, trajectories in tqdm(
        trajectories_by_mmsi.items(), desc="Saving formatted trajectories"
    ):
        for i, trajectory in enumerate(trajectories):
            # Unix seconds (UTC), independent of the datetime64 storage for Pandas compatibility
            dt_utc = pd.to_datetime(trajectory["date time utc"], utc=True)
            timestamp_unix = (dt_utc - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)

            if mmsi in anomaly_conditions:
                start_time, end_time = anomaly_conditions[mmsi]
                if min(timestamp_unix) >= start_time and max(timestamp_unix) <= end_time:
                    anomaly_label = 1
                else:
                    anomaly_label = 0
            else:
                anomaly_label = 0

            trajectory_info = {
                "mmsi": mmsi,
                "track_length": len(trajectory),
                "lat": trajectory["latitude"].tolist(),
                "lon": trajectory["longitude"].tolist(),
                "speed": trajectory["speed over ground"].tolist(),
                "course": trajectory["course over ground"].tolist(),
                "timestamp": timestamp_unix,
                "anomaly_label": anomaly_label,
            }
            all_trajectories[f"{mmsi}_Traj_{i+1}"] = trajectory_info

    filter_str = "_filtered" if filter_with_plygon else ""
    import pickle

    with open(os.path.join(output_filepath, f"formatted_trajectories{filter_str}.pkl"), "wb") as f:
        pickle.dump(all_trajectories, f)
    print(
        f'Formatted trajectory data has been successfully saved to {os.path.join(output_filepath, f"formatted_trajectories{filter_str}.pkl")}.'
    )


if __name__ == "__main__":
    main()
