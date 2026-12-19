"""
This script downloads ship data from https://kystdatahuset.no/ws/api/ais/positions/within-geom-time based on a specified configuration.
The data is saved in JSON format for each time interval, with intelligent retry mechanisms in case of server timeouts.

Functions:
    - main(input_filepath): Main function that drives the download process.

Usage:
    - The script reads configuration parameters such as start date, end date, polygon area, and data storage path from a JSON file.
    - If the server request times out, the script retries downloading the data with increasing wait times.

Parameters:
    input_filepath (str): The folder path where downloaded data will be saved.

Features:
    - Handles incremental data download for specified intervals.
    - Skips files that have already been downloaded.
    - Retries with backoff strategy (exponential backoff) in case of a timeout.

Dependencies:
    - requests, json, os, datetime, tqdm, pathlib, click, time

Configuration File Location:
    - The JSON configuration file should be located at 'config/data_config.json'. This file contains necessary settings such as start date, end date, polygon area, and download intervals.

"""

import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import click
import requests
from tqdm import tqdm


@click.command()
@click.argument(
    "data_config_path", default="config/data_config.json", type=click.Path(exists=True)
)
def main(data_config_path: str) -> None:
    """Download ship AIS data from the configured service.

    Parameters:
        data_config_path (str): Path to the JSON configuration file containing download parameters.

    Returns:
        None
    """
    # 0. Load configuration
    with open(data_config_path) as file:
        config = json.load(file)

    # 1. Save data path
    input_filepath = config["raw_path"]
    Path(input_filepath).mkdir(parents=True, exist_ok=True)  # Create folder if it doesn't exist.

    # 2. Set the URL, start date, end date, and region for this study.
    url = "https://kystdatahuset.no/ws/api/ais/positions/within-geom-time"
    headers = {"Accept": "text/plain", "Content-Type": "application/json"}

    # Start and end date of interest.
    start_date_string = config["start_date_string"]
    end_date_string = config["end_date_string"]

    # Region of interest (polygon).
    polygon_area = config["polygon_area"]

    start_date = datetime.strptime(start_date_string, "%Y-%m-%dT%H:%M:%S")
    end_date = datetime.strptime(end_date_string, "%Y-%m-%dT%H:%M:%S")

    # 3. Download files as per the given time range and region, saving them in the input_filepath.
    interval = int(config["interval"])  # Interval in days
    intervals = []
    current_start_date = start_date

    while current_start_date < end_date:
        current_end_date = min(current_start_date + timedelta(days=interval), end_date)
        intervals.append((current_start_date, current_end_date))
        current_start_date = current_end_date

    # Make requests for each interval and save responses to separate JSON files
    for start, end in tqdm(intervals, desc="Downloading AIS Data"):
        file_name = f'ais_data_{start.strftime("%Y%m%d")}_to_{end.strftime("%Y%m%d")}.json'
        file_path = os.path.join(input_filepath, file_name)

        # Skip existing files
        if os.path.exists(file_path):
            print(f"File {file_name} already exists. Skipping...")
            continue

        payload = {
            "geom": polygon_area,
            "start": start.strftime("%Y-%m-%dT%H:%M:%S"),
            "end": end.strftime("%Y-%m-%dT%H:%M:%S"),
            "minSpeed": 0.0,
        }

        retry_attempt = 0
        max_retries = 10
        base_wait_time = 60  # Start with 1 minute

        while retry_attempt < max_retries:
            try:
                # Use an increased timeout value to allow for large downloads
                response = requests.post(url, headers=headers, json=payload, timeout=120)

                if response.status_code == 200:
                    with open(file_path, "w") as f:
                        json.dump(response.json(), f)
                    print(f"Data for period {start} to {end} successfully written to {file_name}")
                    break  # Exit retry loop if successful
                else:
                    print(
                        f"Failed to retrieve data for period {start} to {end}. Status Code: {response.status_code}"
                    )
                    break  # If not a timeout issue, exit the retry loop

            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                # Handle both timeout and connection errors with retry logic
                retry_attempt += 1
                wait_time = base_wait_time * (2 ** (retry_attempt - 1))  # Exponential backoff
                print(
                    f"Attempt {retry_attempt}/{max_retries} failed for period {start} to {end}: {str(e)}. "
                    f"Waiting for {wait_time // 60} minutes before retrying..."
                )
                time.sleep(wait_time)

        else:
            # If max retries are reached without success
            print(f"Max retries reached for period {start} to {end}. Skipping this interval.")


if __name__ == "__main__":
    main()
