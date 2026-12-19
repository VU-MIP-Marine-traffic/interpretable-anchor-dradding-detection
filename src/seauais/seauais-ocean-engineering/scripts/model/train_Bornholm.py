"""Training script for SEAuAIS models on Bornholm region data.

This script configures, trains, and evaluates SEAuAIS models with multiple
configurations on the Bornholm AIS trajectory dataset.
"""

# Imports
import json
import os
import pickle
from pathlib import Path
from typing import Any

import click
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import LambdaLR

from model_utils.config import ModelConfigLoader, train_config
from model_utils.helper import lr_lambda
from model_utils.train import train
from SEAuAIS.preproc import preproc_func_Bornholm
from SEAuAIS.SEAuAIS_model import define_model


def main(
    model_name: str,
    config_loader: Any,
    data_config_path: str,
    output_file_path: str,
) -> None:
    """Configure and train a SEAuAIS model on Bornholm data.

    Parameters:
        model_name (str): Identifier for the model configuration to train.
        config_loader (Any): Loaded model configuration object.
        data_config_path (str): Path to the data configuration JSON.
        output_file_path (str): Output directory for metrics, figures, and model weights.

    Returns:
        None
    """
    ### --- Run preparation --- ###
    # Loadning config
    with open(data_config_path) as file:
        config_data = json.load(file)

    # coords_str = config_data['polygon_area'].replace("POLYGON((", "").replace("))", "")
    # coords = [list(map(float, pt.split())) for pt in coords_str.split(",")]
    # xs = [pt[0] for pt in coords]
    # ys = [pt[1] for pt in coords]

    # Loadning model config
    # Model = ModelConfiguration[model_name]
    print(f"Model run: {model_name}")
    model_config = config_loader.get_model_params(model_name)

    # Creating folder for metris and figures
    os.makedirs(output_file_path, exist_ok=True)
    run_folder = os.path.join(output_file_path, model_name)
    os.makedirs(run_folder, exist_ok=True)

    # Updating paths for run
    config_loader.update_save_path(model_name, run_folder + os.sep, "train_path")
    config_loader.update_save_path(
        model_name, config_data["processed_path_Unlabelled"], "data_path_Unlabelled"
    )
    config_loader.update_save_path(
        model_name, config_data["processed_path_Labelled"], "data_path_Labelled"
    )

    # Dumping run configuration to created folder
    with open(os.path.join(run_folder, f"{model_name}_config.json"), "w") as f:
        json.dump(model_config, f, indent=4)

    # Setting seed for reproducibility and to have same initialization for each k-fold
    torch.manual_seed(model_config["seed"])

    ### Loading Config ###
    # Model parameters
    params = {
        "n_features": model_config[
            "n_features"
        ],  # Number of features to use i.e. 4: lat,lon,speed,course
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

    # Run parameters
    batch_size = model_config["batch_size"]
    num_workers = model_config["num_workers"]
    num_epochs = model_config["num_epochs"]
    print_counter = model_config[
        "print_counter"
    ]  # Print training summary every "print_counter" epochs
    early_stopping = model_config["early_stopping"] if model_config["early_stopping"] else 0
    initial_lr = model_config["initial_lr"]
    ### --- Done --- ###
    interim_path = Path("data/interim")

    pred_len_Str = "" if model_config["pred_len"] == 0 else f'{model_config["pred_len"]}_'
    train_data_processed = os.path.join(
        interim_path,
        f'{pred_len_Str}{config_data["sample_rate"]}_nfeat_{model_config["n_features"]}_train_data_Bornholm_nz.pkl',
    )
    test_data_processed = os.path.join(
        interim_path,
        f'{pred_len_Str}{config_data["sample_rate"]}_nfeat_{model_config["n_features"]}_test_data_Bornholm_nz.pkl',
    )
    list_info_path = os.path.join(
        interim_path,
        f'{pred_len_Str}{config_data["sample_rate"]}_nfeat_{model_config["n_features"]}_list_data_info_Bornholm_nz.pkl',
    )
    if not os.path.exists(train_data_processed) or True:
        print("Loading and transforming data...")
        # Preproc the data
        preproc_data_train, list_data_info = preproc_func_Bornholm(
            config_data["processed_path_Unlabelled"],
            model_config,
        )
        preproc_data_test, _ = preproc_func_Bornholm(
            config_data["processed_path_Labelled"],
            model_config,
            mean=list_data_info[1],
            std=list_data_info[2],
        )
        with open(train_data_processed, "wb") as f:
            pickle.dump(preproc_data_train, f)
        with open(test_data_processed, "wb") as f:
            pickle.dump(preproc_data_test, f)
        with open(list_info_path, "wb") as f:
            pickle.dump(list_data_info, f)
        print("Done!")
    else:
        print("Using saved training and test data instead of reloading")
        with open(train_data_processed, "rb") as f:
            preproc_data_train = pickle.load(f)
        with open(list_info_path, "rb") as f:
            list_data_info = pickle.load(f)
        with open(test_data_processed, "rb") as f:
            preproc_data_test = pickle.load(f)

    X_train, y_train = preproc_data_train["X"], preproc_data_train["y"]
    X_test, y_test = preproc_data_test["X"], preproc_data_test["y"]

    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train, test_size=model_config["val_split"], random_state=model_config["seed"]
    )
    trainset = list(zip(X_train_split, y_train_split))
    valset = list(zip(X_val, y_val))
    testset = list(zip(X_test, y_test))

    # Pay attention to the training data being shuffled and the test data not being.
    # Training with unshuffled train data leads to much worse model performance.
    # The test data is kept unshuffled to make it easier to track the indexes of the various ships during inference.
    dataloader_train = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers  # shuffle = True
    )
    dataloader_val = torch.utils.data.DataLoader(
        valset, batch_size=10 * batch_size, shuffle=False, num_workers=num_workers
    )
    dataloader_test = torch.utils.data.DataLoader(
        testset, batch_size=10 * batch_size, shuffle=False, num_workers=num_workers
    )

    # Create a tensor to store lat/lon stds by category (shape: [num_classes, 2])
    class_stds = np.zeros([model_config["num_classes"], 2])

    # Calculate std for each category
    for i in range(model_config["num_classes"]):
        # Create a mask for this category
        mask = y_train == i

        # Extract data for this category
        category_data = X_train[mask].numpy()

        # Create a mask for valid values (assuming 0 is used for padding)
        valid_mask = (category_data[:, :, 0] != 0) & (category_data[:, :, 1] != 0)

        # Extract valid lat/lon values and denormalize them
        valid_lat = (
            category_data[:, :, 0][valid_mask] * list_data_info[2][0] + list_data_info[1][0]
        )
        valid_lon = (
            category_data[:, :, 1][valid_mask] * list_data_info[2][1] + list_data_info[1][1]
        )

        # Calculate std for lat/lon values
        std_lat = np.std(valid_lat) if len(valid_lat) > 0 else 0.0
        std_lon = np.std(valid_lon) if len(valid_lon) > 0 else 0.0

        # Store in target_stds tensor
        class_stds[i, 0] = std_lat
        class_stds[i, 1] = std_lon

    params["means"] = list_data_info[1]
    params["stds"] = list_data_info[2]

    # Loading the model
    net = define_model(params)
    net.initialize_LandGrid(config_data["polygon_area"], data_dir=interim_path)
    net.initialize_class_stds(class_stds)
    fine_tune = False
    use_other_ROI = False
    if fine_tune:  # model_config['fine_tune']:
        if use_other_ROI:
            config_loader_other_ROI = ModelConfigLoader.from_json("config/best_model_config.json")
            model_config_other_ROI = config_loader_other_ROI.get_model_params(
                "best_model_mse_land_prob_tot_loss_01_b64_4kepoc_wait"
            )
            del config_loader_other_ROI
            path_model = os.path.join(
                model_config_other_ROI["train_path"], "lowest_test_recon_model.pth"
            )
            del model_config_other_ROI
        else:
            path_model = os.path.join(run_folder, "lowest_test_recon_model.pth")
        net.load_state_dict(torch.load(path_model))
        run_folder = os.path.join(run_folder, "fine_tune_new")
        os.makedirs(run_folder, exist_ok=True)
        config_loader.update_save_path(model_name, run_folder + os.sep, "fine_tune_path")
        early_stopping = early_stopping // 2 if early_stopping > 1 else early_stopping
        print_counter = print_counter // 2 if print_counter > 1 else print_counter

    optimizer = torch.optim.Adam(net.parameters(), lr=initial_lr)
    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

    # Class to easily parse training parameters
    run_config = train_config(
        model=net,
        coefs=model_config["coefs"],
        proto_loss_weights=model_config["proto_loss_weights"],
        num_epochs=num_epochs,
        dataloader_train=dataloader_train,
        dataloader_val=dataloader_val,
        dataloader_test=dataloader_test,
        scheduler=scheduler,
        optimizer=optimizer,
        run_folder=run_folder,
        print_counter=print_counter,
        is_elim=model_config["is_elim"],
        num_pantypes=model_config["class_pantypes"],
        v_factor=model_config["v_factor"],
        early_stopping=early_stopping,
    )

    # Training
    train(run_config)


@click.command()
@click.argument(
    "data_config_path", default="config/data_config_Bornholm.json", type=click.Path(exists=True)
)  # input_filepath = "./data/raw/Svalbard_Full/"
@click.argument(
    "model_config_path", default="config/Bornholm_model_config.json", type=click.Path(exists=True)
)  # input_filepath = "./data/raw/Svalbard_Full/"
@click.option("--model_name", default=None, type=str)
@click.option("--output_file_path", default="models/", type=click.Path())
def click_input_and_run(
    data_config_path: str, model_config_path: str, output_file_path: str, model_name: str
) -> None:
    """
    Command line interface for loading configuration files, selecting a model, and running the main function to process trajectory data and train the model.

    Args:
        data_config_path (str): Path to the data configuration file.
        model_config_path (str): Path to the model configuration file.
        output_file_path (str): Path to the output directory for saving results.
        model_name (str): Name of the model to run (optional).

    Returns:
        None
    """
    config_loader = ModelConfigLoader.from_json(model_config_path)
    model_names = config_loader.get_all_model_keys()
    if len(model_names) == 1 and model_name is None:
        model_name = model_names[0]
        main(model_name, config_loader, data_config_path, output_file_path)
    elif model_name is None and len(model_names) > 1:
        raise ValueError("Multiple model names found. Please specify a model name to run.")
    else:
        main("MODEL_1", config_loader, data_config_path, output_file_path)


if __name__ == "__main__":
    click_input_and_run()
