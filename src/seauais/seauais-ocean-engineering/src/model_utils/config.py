"""Configuration dataclasses and helpers for training models."""

import json
from dataclasses import dataclass
from typing import Any, Dict, List

import torch


@dataclass
class train_config:
    """
    Dataclass representing the configuration for training a model.

    Attributes:
        model: The model object to be trained.
        coefs: A dictionary containing coefficients.
        proto_loss_weights: A dictionary containing weights for pantype loss.
        num_epochs: The number of epochs for training.
        dataloader_train: The training dataloader object.
        dataloader_test: The testing dataloader object.
        scheduler: The scheduler object for adjusting learning rate.
        optimizer: The optimizer object for model optimization.
        run_folder: The folder path for saving training results.
        print_counter: The counter for printing training progress.
        is_elim: A boolean indicating whether to use elimination.
        v_factor: A float representing the factor for validation loss comparison.
        early_stopping: An integer specifying the early stopping criteria.
    """

    model: torch.nn.Module
    coefs: dict
    proto_loss_weights: dict
    num_epochs: int
    dataloader_train: torch.utils.data.DataLoader
    dataloader_val: torch.utils.data.DataLoader
    dataloader_test: torch.utils.data.DataLoader
    scheduler: torch.optim.lr_scheduler.LRScheduler
    optimizer: torch.optim.Optimizer
    run_folder: str
    print_counter: int
    is_elim: bool
    num_pantypes: int
    v_factor: float
    early_stopping: int


@dataclass
class ModelConfigLoader:
    """
    A class for loading, retrieving, and updating model configuration data from a JSON file.

    Attributes:
        config_data (Dict[str, Dict[str, Any]]): A dictionary containing model configuration data.
        file_path (str): The file path to the JSON configuration file. Used to initialize config_data).

    Methods:
        from_json(cls, file_path: str) -> 'ModelConfigLoader': Class method to load config from a JSON file.
        get_model_params(model_name: str) -> Dict[str, Any]: Retrieve parameters for a given model name.
        get_all_model_keys() -> List[str]: Return a list of all model keys in the configuration.
        update_save_path(model_name: str, new_path: str, key_name: str) -> None: Update the save_path for a model and save changes to the JSON file.
    """

    config_data: Dict[str, Dict[str, Any]]
    file_path: str

    @classmethod
    def from_json(cls, file_path: str) -> "ModelConfigLoader":
        """Class method to load config from JSON file."""
        with open(file_path) as file:
            config_data = json.load(file)
        return cls(config_data, file_path)

    def get_model_params(self, model_name: str) -> Dict[str, Any]:
        """Retrieve parameters for a given model name."""
        model_key = f"{model_name}"
        if model_key == "ALL" or model_key == "SINGLE_SET":
            return self.config_data
        else:
            if model_key not in self.config_data:
                raise KeyError(f"Model parameters for {model_name} not found.")
            return self.config_data[model_key]

    def get_all_model_keys(self) -> List[str]:
        """Return a list of all model keys in the configuration."""
        return list(self.config_data.keys())

    def update_save_path(self, model_name: str, new_path: str, key_name: str) -> None:
        """Update the save_path for the specified model and save the changes to the JSON file."""
        model_key = f"{model_name}"
        if model_key not in self.config_data:
            raise KeyError(f"Model parameters for {model_name} not found.")

        # Update the save_path
        self.config_data[model_key][key_name] = new_path

        # Save the updated configuration back to the JSON file
        with open(self.file_path, "w") as file:
            json.dump(self.config_data, file, indent=4)
