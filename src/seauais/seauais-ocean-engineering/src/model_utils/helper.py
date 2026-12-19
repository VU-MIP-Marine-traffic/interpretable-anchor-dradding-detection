"""Utility helpers for run directories, LR scheduling, and model selection."""

# Imports
import json
import os
from datetime import datetime
from typing import Optional, Tuple

import pandas as pd


# Function to create a new directory for each run
def create_run_directory(base_path: str = "runs") -> str:
    """
    Create a run directory based on the current timestamp within the specified base path.

    Parameters:
    - base_path (str): The base directory path where the run directory will be created. Defaults to 'runs'.

    Returns:
    - str: The path of the created run directory.
    """
    # Create a base directory if it doesn't exist
    os.makedirs(base_path, exist_ok=True)

    # Create a unique directory name based on the current timestamp
    run_dir = os.path.join(base_path, datetime.now().strftime("%m-%d_%H%M"))

    # Create the run directory
    os.makedirs(run_dir, exist_ok=True)

    return run_dir


# Define the lambda function to control the learning rate decay
def lr_lambda(epoch: int) -> float:
    """
    Calculate the learning rate adjustment factor based on the epoch number.

    The function returns a factor that linearly decreases the learning rate:
    - From 1e-3 to 1e-4 over the first 500 epochs.
    - From 1e-4 to 1e-5 over the next 500 epochs.

    Args:
        epoch (int): The current epoch number.

    Returns:
        float: The learning rate adjustment factor.
    """
    if epoch <= 500:
        return 1.0 - (epoch / 500) * 0.9  # Reduces from 1e-3 to 1e-4 over 500 epochs
    else:
        return (
            0.1 - ((epoch - 500) / 500) * 0.09
        )  # Reduces from 1e-4 to 1e-5 over the next 500 epochs


def get_best_folder(
    base_folder: str, column_name: str, include_VAE: bool = False
) -> Optional[Tuple[dict, str]]:
    """
    Finds the folder with the best mean score for a specified column within a base directory.

    Parameters:
    base_folder (str): The directory to search for folders containing model data.
    column_name (str): The column name in the data files to evaluate scores.
    include_VAE (bool): Whether to include VAE models in the evaluation. Defaults to False.

    Returns:
    Tuple: A tuple containing the best model configuration and the path to the folder with the best score.
    If no valid data is found, returns a message indicating the absence of valid data.
    """
    pickle_file_name = "train_test_metrics.pkl"  # Name of pickle files with summary statistics (defined in main loop)
    # column_name = "best_score"  # Best reconstruction loss column (defined in trian)

    best_score = None
    best_folder = None

    # Traverse each folder in the base directory
    for folder in os.listdir(base_folder):
        folder_path = os.path.join(base_folder, folder)

        if os.path.isdir(folder_path):
            file_path = os.path.join(folder_path, pickle_file_name)

            if os.path.exists(file_path):
                df = pd.read_pickle(file_path)

                if column_name in df.columns:
                    # Calculate the mean for the specified column
                    score = df[column_name].min()

                    # Update the best score and folder name if this score is better
                    with open(os.path.join(folder_path, f"{folder}_config.json")) as f:
                        config = json.load(f)

                    if best_score is None or (
                        score < best_score
                        and (bool(config["coefs"]["kl"]) if not include_VAE else True)
                    ):
                        best_score = score
                        best_folder = folder
                        path_best_folder = folder_path

    if best_folder:
        print(
            f"The folder with the best (lowest) score for column '{column_name}' is: {best_folder} with a score of {best_score}"
        )
        # print(f"Best hyper parameter configuration is:")
        with open(os.path.join(path_best_folder, f"{best_folder}_config.json")) as f:
            config = json.load(f)
        best_model_config = {f"{best_folder}": config}
        # Save the best model configuration to a new JSON file
        with open("../../config/best_model_config.json", "w") as f:
            json.dump(best_model_config, f, indent=4)
        return config, path_best_folder
    else:
        print(f"No valid data found for column '{column_name}'.")
        return None
