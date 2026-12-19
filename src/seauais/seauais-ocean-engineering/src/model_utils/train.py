"""Training loops and utilities for SEAuAIS models."""

# import os
# os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import pickle
import time
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

# import SEAuAIS.SEAuAIS_pred_train_and_test as pred_tnt
import SEAuAIS.SEAuAIS_train_and_test as tnt
from SEAuAIS.DB_score import db_score

# matplotlib.use("Agg")  # Prevents plots from opening in a GUI


def _pantype_elim(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer, ood_protos_idx: np.ndarray
) -> None:
    """
    Pantype elimination function that removes pantypes from the model based on given indices.

    Args:
        model (torch.nn.Module): The neural network model.
        optimizer (torch.optim.Optimizer): The optimizer for updating model parameters.
        ood_protos_idx (np.array): Indices of pantypes to eliminate.
    """
    model.eval()
    with torch.no_grad():
        print("\nENTERING PROTOTYPE ELIMINATION PHASE")
        p_elim_idx = ood_protos_idx  # Indicies of protos to eliminate
        n_protos_pt = model.pantype_vectors.shape[0]  # Total number of protos currently in model
        p_remain_full = list(
            range(0, n_protos_pt)
        )  # List of indicies for all current protos in model
        p_remain_idx = list(
            np.delete(p_remain_full, p_elim_idx)
        )  # List of indicies for protos after elimination

        # Save protos before elim
        # pantypes_pre_elim = model.pantype_vectors # Save protos before elimination
        # Eliminating pantypes. optionally dont add to optimizer to lock the pantypes.
        model.pantype_vectors = torch.nn.parameter.Parameter(model.pantype_vectors[p_remain_idx])
        optimizer.add_param_group({"params": model.pantype_vectors})  # Adding to optimizer
        # n_protos_post = model.pantype_vectors.shape[0] # Total number of protos after elim

        # Keeping of track of pantype class belongings after elimination
        # proto_class_pre_elim = model.proto_class
        proto_pr_class_pre_elim = model.protos_pr_class
        model.proto_class = model.proto_class[p_remain_idx]

        # One-hot encoded pantype class vectors with dimension [n_protos,n_classes]
        # pantype_class_identity_pre_elim =  model.pantype_class_identity
        model.pantype_class_identity = model.pantype_class_identity[p_remain_idx]

        # The current number of pantypes for each class. Used for diagnostics during training
        # protos_pr_class = np.zeros(model.num_classes)
        for k in range(model.num_classes):
            model.protos_pr_class[k] = sum(model.pantype_class_identity[:, k])

        # Save last layer before elim
        # last_layer_pre_elim = model.last_layer.weight # Save layer before elimination

        # Updating the nodes in the last layer according the current number of active pantypes.
        model.last_layer.weight = torch.nn.parameter.Parameter(
            model.last_layer.weight[:, p_remain_idx]
        )
        optimizer.add_param_group(
            {"params": model.last_layer.weight}
        )  # Adding parameter to optimizer

        print(f"Protos per class befire elimination: {proto_pr_class_pre_elim}")
        print(f"Protos per class after elimination: {model.protos_pr_class}")
        print(f"Total number of protos after elimination: {int(sum(model.protos_pr_class))}")


def train(train_config: object) -> Tuple[pd.DataFrame, float]:
    """
    Train the model using the provided configuration.

    Args:
        train_config (object): Configuration object containing model, number of epochs, coefficients, dataloaders, scheduler, optimizer, print counter, and run folder.

    Returns:
        pandas.DataFrame: DataFrame containing training and testing metrics.
    """
    # Loading model
    net = train_config.model

    # loading coefficients  for model
    coefs = train_config.coefs
    proto_loss_weights = train_config.proto_loss_weights

    # Dataloaders
    dataloader_train = train_config.dataloader_train
    dataloader_val = train_config.dataloader_val
    dataloader_test = train_config.dataloader_test

    # Run parameters
    scheduler = train_config.scheduler
    optimizer = train_config.optimizer
    num_epochs = train_config.num_epochs

    print_counter = train_config.print_counter
    early_stopping = train_config.early_stopping
    patience = early_stopping

    run_folder = Path(train_config.run_folder)

    # Volume loss control parameters. Not relevant in current model, but could be used
    # if the model is used with pantype elimination. Here it could be necessary to control the
    # volume loss during training, since less pantypes cause the volume to be smaller.
    v_factor = train_config.v_factor  # volume loss scaling factor
    # v_factor_init = (
    #     1  # the initial volume loss scaling saved to potentially downscale volume factor post elim
    # )

    # Elimination is only initialized when relevant conditions are met
    is_elim_run = train_config.is_elim
    is_elim = False

    is_warmup = False  # True if train_config.num_pantypes > 10 else False
    # Lists for saving train and test metrics
    train_acc_list, val_acc_list, test_acc_list = [], [], []
    train_ce_list, val_ce_list, test_ce_list = [], [], []
    train_rec_list, val_rec_list, test_rec_list = [], [], []
    train_kl_list, val_kl_list, test_kl_list = [], [], []
    train_vol_list, val_vol_list, test_vol_list = [], [], []
    train_orth_list, val_orth_list, test_orth_list = [], [], []
    train_DB_list, val_DB_list, test_DB_list = [], [], []

    train_proto_loss_list = []

    ood_epoch = []
    if is_warmup:
        num_epochs_warmup = 1  # 100#train_config.num_pantypes/10
        for _epoch in range(1, num_epochs_warmup):
            optimizer.param_groups[0]["lr"] = 1e-8

            # Train loop
            (
                train_acc,
                train_ce,
                train_recon,
                train_kl,
                train_vol,
                train_sim_scores,
                train_z,
                train_orth,
                _,
                _,
            ) = tnt.train(
                is_elim=is_elim,
                v_factor=v_factor,
                model=net,
                coefs=coefs,
                proto_loss_weights=proto_loss_weights,
                optimizer=optimizer,
                dataloader=dataloader_train,
                is_warmup=is_warmup,
            )

        optimizer.param_groups[0]["lr"] = scheduler.get_last_lr()[0]
    # Initialize the lowest test reconstruction error to a high value at the start
    lowest_metric = 10e10

    # For timing information
    start = time.time()

    for epoch in range(1, num_epochs + 1):
        # Train loop
        (
            train_acc,
            train_ce,
            train_recon,
            train_kl,
            train_vol,
            train_sim_scores,
            train_z,
            train_orth,
            _,
            train_proto_loss,
        ) = tnt.train(
            is_elim=is_elim,
            v_factor=v_factor,
            model=net,
            coefs=coefs,
            proto_loss_weights=proto_loss_weights,
            optimizer=optimizer,
            dataloader=dataloader_train,
        )

        # Calculating Davies–Bouldin (DB) scores of pantypes
        db_out_train = db_score(
            train_z, net.get_pantypes().cpu().detach().numpy(), train_sim_scores
        )

        # Indeces of pantypes to eliminate based on the DB-score
        ood_protos_idx = db_out_train[1]
        ood_epoch.append(len(ood_protos_idx))

        # Condtions to enter the pantype elimination
        # 1: Set by user
        # 2: After 5% of epochs
        # 3: At least one pantype to be eliminated based on the DB-score
        # 4: Pantypes to be eliminated is stable ie the same for current and last epoch
        if (
            (is_elim_run)
            and ((epoch > int(num_epochs * 0.05)) and epoch > 20)  # 1
            and (len(ood_protos_idx) > 0)  # 2
            and (ood_epoch[epoch - 1] == ood_epoch[epoch - 2])  # 3  # 4
        ):
            is_elim = True
            _pantype_elim(net, optimizer, ood_protos_idx)

        # Test loop
        (
            val_acc,
            val_ce,
            val_recon,
            val_kl,
            val_vol,
            val_sim_scores,
            val_z,
            val_orth,
            _,
            _,
        ) = tnt.test(is_elim=is_elim, v_factor=v_factor, model=net, dataloader=dataloader_val)
        (
            test_acc,
            test_ce,
            test_recon,
            test_kl,
            test_vol,
            test_sim_scores,
            test_z,
            test_orth,
            _,
            _,
        ) = tnt.test(is_elim=is_elim, v_factor=v_factor, model=net, dataloader=dataloader_test)

        train_acc_list.append(train_acc)
        val_acc_list.append(val_acc)
        test_acc_list.append(test_acc)

        train_ce_list.append(train_ce)
        val_ce_list.append(val_ce)
        test_ce_list.append(test_ce)

        train_rec_list.append(train_recon)
        val_rec_list.append(val_recon)
        test_rec_list.append(test_recon)

        train_kl_list.append(train_kl)
        val_kl_list.append(val_kl)
        test_kl_list.append(test_kl)

        train_vol_list.append(train_vol)
        val_vol_list.append(val_vol)
        test_vol_list.append(test_vol)

        train_orth_list.append(train_orth)
        val_orth_list.append(val_orth)
        test_orth_list.append(test_orth)

        # Calculating Davies–Bouldin (DB) scores of pantypes
        db_out_val = db_score(val_z, net.get_pantypes().cpu().detach().numpy(), val_sim_scores)
        db_out_test = db_score(test_z, net.get_pantypes().cpu().detach().numpy(), test_sim_scores)

        train_DB_list.append(db_out_train[0])
        val_DB_list.append(db_out_val[0])
        test_DB_list.append(db_out_test[0])

        train_proto_loss_list.append(train_proto_loss)

        # Step the scheduler at the end of each epoch
        scheduler.step()

        # Access and print the current learning rate
        # current_lr = optimizer.param_groups[0]["lr"]

        # Printing estimated training time and update total training time used so far
        if epoch == 1:
            print(
                f"Estimated Training Time:  {round(((time.time()-start)*num_epochs) / 60, 0)} min. Early stopping on with {early_stopping} epochs\n"
            )

        # Save the model if the current test accuracy is higher than the highest recorded accuracy
        model_metric = val_recon  # if dataloader_val is not None else train_recon
        if model_metric < lowest_metric:
            lowest_metric = model_metric  # Update the lowest test accuracy
            # Save the model (You can customize the path and model saving logic)
            torch.save(net.state_dict(), run_folder / "lowest_test_recon_model.pth")  # './models'/
            print(f"New lowest reconstruction error: {round(lowest_metric, 3)}. Model saved!")
            patience = early_stopping
        else:
            patience -= 1

        print(
            f"Epoch {epoch}/{num_epochs}: (Train Acc {round(train_acc, 3)} ), (Val Acc {round(val_acc, 3)} ), (Test Acc {round(test_acc, 3)} ), \
              - (Train Recon {round(train_recon, 3)} ), (Val Recon {round(val_recon, 3)} ), (Test Recon {round(test_recon, 3)} ),\
              - (Pantype loss {round(train_proto_loss, 3)} )\
                - Running train time {round((time.time()-start) / 60, 0)} min (Patience: {patience})"
        )

        final_epoch = patience == 0 or epoch == num_epochs
        if epoch % print_counter == 0 or final_epoch:
            suffix = f"_last_epoch_{epoch}" if final_epoch else ""
            print("save plots")
            # Train and test plot
            train_test_fig = plt.figure()
            plt.plot(
                np.arange(1, epoch + 1),
                train_acc_list,
                color="steelblue",
                linewidth=2,
                label="Train Acc",
                zorder=3,
            )
            plt.plot(
                np.arange(1, epoch + 1),
                val_acc_list,
                color="orange",
                linewidth=2,
                label="Val Acc",
                zorder=2,
            )
            plt.plot(
                np.arange(1, epoch + 1),
                test_acc_list,
                color="green",
                linewidth=2,
                label="Test Acc",
                zorder=1,
            )
            # Add axis labels
            plt.xlabel("Epochs")
            plt.ylabel("Accuracy")
            # Add a title (optional)
            plt.title(f"Training, Validation and Test Accuracies over Epochs ({epoch})")
            plt.legend()
            plt.savefig(run_folder / f"Accuracy{suffix}.jpg")
            plt.savefig(run_folder / f"Accuracy{suffix}.pdf")
            plt.close(train_test_fig)

            # Reconstruction plot
            recon_plot = plt.figure()
            plt.plot(
                np.arange(1, epoch + 1),
                train_rec_list,
                color="steelblue",
                linewidth=2,
                label="Train Reconstruction",
                zorder=3,
            )
            plt.plot(
                np.arange(1, epoch + 1),
                val_rec_list,
                color="orange",
                linewidth=2,
                label="Val Reconstruction",
                zorder=2,
            )
            plt.plot(
                np.arange(1, epoch + 1),
                test_rec_list,
                color="green",
                linewidth=2,
                label="Test Reconstruction",
                zorder=1,
            )
            # Add axis labels
            plt.xlabel("Epochs")
            plt.ylabel("Loss")
            # Add a title (optional)
            plt.title(f"Training, Validation and Test reconstruction loss over Epochs ({epoch})")
            plt.legend()
            plt.savefig(run_folder / f"Reconstruction{suffix}.jpg")
            plt.savefig(run_folder / f"Reconstruction{suffix}.pdf")
            plt.close(recon_plot)

            # DB Score plot
            DB_plot = plt.figure()
            plt.plot(
                np.arange(1, epoch + 1),
                train_DB_list,
                color="steelblue",
                linewidth=2,
                label="Train DB-score",
                zorder=3,
            )
            plt.plot(
                np.arange(1, epoch + 1),
                val_DB_list,
                color="orange",
                linewidth=2,
                label="Val DB-score",
                zorder=2,
            )
            plt.plot(
                np.arange(1, epoch + 1),
                test_DB_list,
                color="green",
                linewidth=2,
                label="Test DB-score",
                zorder=1,
            )
            # Add axis labels
            plt.xlabel("Epochs")
            plt.ylabel("DB-Score")
            # Add a title (optional)
            plt.title(f"Training, Validation and Test DB-score over Epochs ({epoch})")
            plt.legend()
            plt.savefig(run_folder / f"DB_score{suffix}.jpg")
            plt.savefig(run_folder / f"DB_score{suffix}.pdf")
            plt.close(DB_plot)

            # DB Score plot
            if train_proto_loss_list is not None:
                proto_plot = plt.figure()
                plt.plot(
                    np.arange(1, epoch + 1),
                    train_proto_loss_list,
                    color="steelblue",
                    linewidth=2,
                    label="Train proto loss",
                    zorder=3,
                )
                # Add axis labels
                plt.xlabel("Epochs")
                plt.ylabel("Proto Loss")
                # Add a title (optional)
                plt.title(f"Training Proto loss over Epochs ({epoch})")
                plt.legend()
                plt.savefig(run_folder / f"Proto{suffix}.jpg")
                plt.savefig(run_folder / f"Proto{suffix}.pdf")
                plt.close(proto_plot)

            plt.close("all")

        if patience == 0 and early_stopping != 0:
            print(
                f"Training stopped due to early stopping of {early_stopping} epochs with no improvement."
            )
            break

    # Creating a DataFrame from the lists
    data = {
        "train_acc": train_acc_list,
        "val_acc": val_acc_list,
        "test_acc": test_acc_list,
        "train_ce": train_ce_list,
        "val_ce": val_ce_list,
        "test_ce": test_ce_list,
        "train_rec": train_rec_list,
        "val_rec": val_rec_list,
        "test_rec": test_rec_list,
        "train_kl": train_kl_list,
        "val_kl": val_kl_list,
        "test_kl": test_kl_list,
        "train_vol": train_vol_list,
        "val_vol": val_vol_list,
        "test_vol": test_vol_list,
        "train_orth": train_orth_list,
        "val_orth": val_orth_list,
        "test_orth": test_orth_list,
        "train_DB": train_DB_list,
        "val_DB": val_DB_list,
        "test_DB": test_DB_list,
        "train_proto_loss": train_proto_loss_list,
    }
    df = pd.DataFrame(data)

    # Saving the DataFrame to a pickle file
    with open(run_folder / "train_test_metrics.pkl", "wb") as f:
        pickle.dump(df, f)

    # save model
    torch.save(net.state_dict(), run_folder / "last_epoch_model.pth")
    return df, lowest_metric


# def train_pred(train_config: object) -> Tuple[pd.DataFrame, float]:
#     """
#     Train the model using the provided configuration.

#     Args:
#         train_config (object): Configuration object containing model, number of epochs, coefficients, dataloaders, scheduler, optimizer, print counter, and run folder.

#     Returns:
#         pandas.DataFrame: DataFrame containing training and testing metrics.
#     """
#     # Loading model
#     net = train_config.model

#     # loading coefficients  for model
#     coefs = train_config.coefs
#     proto_loss_weights = train_config.proto_loss_weights

#     # Dataloaders
#     dataloader_train = train_config.dataloader_train
#     dataloader_val = train_config.dataloader_val
#     dataloader_test = train_config.dataloader_test

#     # Run parameters
#     scheduler = train_config.scheduler
#     optimizer = train_config.optimizer
#     num_epochs = train_config.num_epochs

#     print_counter = train_config.print_counter
#     early_stopping = train_config.early_stopping
#     patience = early_stopping

#     run_folder = Path(train_config.run_folder)

#     # Volume loss control parameters. Not relevant in current model, but could be used
#     # if the model is used with pantype elimination. Here it could be necessary to control the
#     # volume loss during training, since less pantypes cause the volume to be smaller.
#     v_factor = train_config.v_factor  # volume loss scaling factor
#     # v_factor_init = (
#     #     1  # the initial volume loss scaling saved to potentially downscale volume factor post elim
#     # )

#     # Elimination is only initialized when relevant conditions are met
#     is_elim_run = train_config.is_elim
#     is_elim = False

#     is_warmup = False  # True if train_config.num_pantypes > 10 else False
#     # Lists for saving train and test metrics
#     train_acc_list, val_acc_list, test_acc_list = [], [], []
#     train_ce_list, val_ce_list, test_ce_list = [], [], []
#     train_rec_list, val_rec_list, test_rec_list = [], [], []
#     train_rec_pred_list, val_rec_pred_list, test_rec_pred_list = [], [], []
#     train_kl_list, val_kl_list, test_kl_list = [], [], []
#     train_vol_list, val_vol_list, test_vol_list = [], [], []
#     train_orth_list, val_orth_list, test_orth_list = [], [], []
#     train_DB_list, val_DB_list, test_DB_list = [], [], []

#     ood_epoch = []
#     if is_warmup:
#         num_epochs_warmup = 1  # 100#train_config.num_pantypes/10
#         for _epoch in range(1, num_epochs_warmup):
#             optimizer.param_groups[0]["lr"] = 1e-8

#             # Train loop
#             (
#                 train_acc,
#                 train_ce,
#                 train_recon,
#                 train_pred,
#                 train_kl,
#                 train_vol,
#                 train_sim_scores,
#                 train_z,
#                 train_orth,
#                 _,
#                 _,
#                 _,
#             ) = pred_tnt.train(
#                 is_elim=is_elim,
#                 v_factor=v_factor,
#                 model=net,
#                 coefs=coefs,
#                 proto_loss_weights=proto_loss_weights,
#                 optimizer=optimizer,
#                 dataloader=dataloader_train,
#                 is_warmup=is_warmup,
#             )

#         optimizer.param_groups[0]["lr"] = scheduler.get_last_lr()[0]
#     # Initialize the lowest test reconstruction error to a high value at the start
#     lowest_metric = 10e10

#     # For timing information
#     start = time.time()

#     for epoch in range(1, num_epochs + 1):
#         # Train loop
#         (
#             train_acc,
#             train_ce,
#             train_recon,
#             train_recon_pred,
#             train_kl,
#             train_vol,
#             train_sim_scores,
#             train_z,
#             train_orth,
#             _,
#             _,
#             train_proto_loss,
#         ) = pred_tnt.train(
#             is_elim=is_elim,
#             v_factor=v_factor,
#             model=net,
#             coefs=coefs,
#             proto_loss_weights=proto_loss_weights,
#             optimizer=optimizer,
#             dataloader=dataloader_train,
#         )

#         # Calculating Davies–Bouldin (DB) scores of pantypes
#         db_out_train = db_score(
#             train_z, net.get_pantypes().cpu().detach().numpy(), train_sim_scores
#         )

#         # Indeces of pantypes to eliminate based on the DB-score
#         ood_protos_idx = db_out_train[1]
#         ood_epoch.append(len(ood_protos_idx))

#         # Condtions to enter the pantype elimination
#         # 1: Set by user
#         # 2: After 5% of epochs
#         # 3: At least one pantype to be eliminated based on the DB-score
#         # 4: Pantypes to be eliminated is stable ie the same for current and last epoch
#         if (
#             (is_elim_run)
#             and ((epoch > int(num_epochs * 0.05)) and epoch > 20)  # 1
#             and (len(ood_protos_idx) > 0)  # 2
#             and (ood_epoch[epoch - 1] == ood_epoch[epoch - 2])  # 3  # 4
#         ):
#             is_elim = True
#             _pantype_elim(net, optimizer, ood_protos_idx)

#         # Test loop
#         (
#             val_acc,
#             val_ce,
#             val_recon,
#             val_recon_pred,
#             val_kl,
#             val_vol,
#             val_sim_scores,
#             val_z,
#             val_orth,
#             _,
#             _,
#             _,
#         ) = pred_tnt.test(is_elim=is_elim, v_factor=v_factor, model=net, dataloader=dataloader_val)
#         (
#             test_acc,
#             test_ce,
#             test_recon,
#             test_recon_pred,
#             test_kl,
#             test_vol,
#             test_sim_scores,
#             test_z,
#             test_orth,
#             _,
#             _,
#             _,
#         ) = pred_tnt.test(
#             is_elim=is_elim, v_factor=v_factor, model=net, dataloader=dataloader_test
#         )

#         train_acc_list.append(train_acc)
#         val_acc_list.append(val_acc)
#         test_acc_list.append(test_acc)

#         train_ce_list.append(train_ce)
#         val_ce_list.append(val_ce)
#         test_ce_list.append(test_ce)

#         train_rec_list.append(train_recon)
#         val_rec_list.append(val_recon)
#         test_rec_list.append(test_recon)

#         train_rec_pred_list.append(train_recon_pred)
#         val_rec_pred_list.append(val_recon_pred)
#         test_rec_pred_list.append(test_recon_pred)

#         train_kl_list.append(train_kl)
#         val_kl_list.append(val_kl)
#         test_kl_list.append(test_kl)

#         train_vol_list.append(train_vol)
#         val_vol_list.append(val_vol)
#         test_vol_list.append(test_vol)

#         train_orth_list.append(train_orth)
#         val_orth_list.append(val_orth)
#         test_orth_list.append(test_orth)

#         # Calculating Davies–Bouldin (DB) scores of pantypes
#         db_out_val = db_score(val_z, net.get_pantypes().cpu().detach().numpy(), val_sim_scores)
#         db_out_test = db_score(test_z, net.get_pantypes().cpu().detach().numpy(), test_sim_scores)

#         train_DB_list.append(db_out_train[0])
#         val_DB_list.append(db_out_val[0])
#         test_DB_list.append(db_out_test[0])

#         # Step the scheduler at the end of each epoch
#         scheduler.step()

#         # Access and print the current learning rate
#         # current_lr = optimizer.param_groups[0]["lr"]

#         # Printing estimated training time and update total training time used so far
#         if epoch == 1:
#             print(
#                 f"Estimated Training Time:  {round(((time.time()-start)*num_epochs) / 60, 0)} min. Early stopping on with {early_stopping} epochs\n"
#             )

#         # Save the model if the current test accuracy is higher than the highest recorded accuracy
#         model_metric = val_recon  # if dataloader_val is not None else train_recon
#         if model_metric < lowest_metric:
#             lowest_metric = model_metric  # Update the lowest test accuracy
#             # Save the model (You can customize the path and model saving logic)
#             torch.save(net.state_dict(), run_folder / "lowest_test_recon_model.pth")  # './models'/
#             print(f"New lowest reconstruction error: {round(lowest_metric, 3)}. Model saved!")
#             patience = early_stopping
#         else:
#             patience -= 1

#         print(
#             f"Epoch {epoch}/{num_epochs}: (Train Acc {round(train_acc, 3)} ), (Val Acc {round(val_acc, 3)} ), (Test Acc {round(test_acc, 3)} ), \
#               - (Train Recon {round(train_recon, 3)} ), (Val Recon {round(val_recon, 3)} ), (Test Recon {round(test_recon, 3)} ), \
#               - (Train Pred {round(train_recon_pred, 3)} ), (Val Pred {round(val_recon_pred, 3)} ), (Test Pred {round(test_recon_pred, 3)} ), \
#                 - Running train time {round((time.time()-start) / 60, 0)} min (Patience: {patience})"
#         )

#         final_epoch = patience == 0 or epoch == num_epochs
#         if epoch % print_counter == 0 or final_epoch:
#             suffix = f"_last_epoch_{epoch}" if final_epoch else ""
#             print("save plots")
#             # Train and test plot
#             train_test_fig = plt.figure()
#             plt.plot(
#                 np.arange(1, epoch + 1),
#                 train_acc_list,
#                 color="steelblue",
#                 linewidth=2,
#                 label="Train Acc",
#                 zorder=3,
#             )
#             plt.plot(
#                 np.arange(1, epoch + 1),
#                 val_acc_list,
#                 color="orange",
#                 linewidth=2,
#                 label="Val Acc",
#                 zorder=2,
#             )
#             plt.plot(
#                 np.arange(1, epoch + 1),
#                 test_acc_list,
#                 color="green",
#                 linewidth=2,
#                 label="Test Acc",
#                 zorder=1,
#             )
#             # Add axis labels
#             plt.xlabel("Epochs")
#             plt.ylabel("Accuracy")
#             # Add a title (optional)
#             plt.title(f"Training, Validation and Test Accuracies over Epochs ({epoch})")
#             plt.legend()
#             plt.savefig(run_folder / f"Accuracy{suffix}.jpg")
#             plt.savefig(run_folder / f"Accuracy{suffix}.pdf")
#             plt.close(train_test_fig)

#             # Reconstruction plot
#             recon_plot = plt.figure()
#             plt.plot(
#                 np.arange(1, epoch + 1),
#                 train_rec_list,
#                 color="steelblue",
#                 linewidth=2,
#                 label="Train Reconstruction",
#                 zorder=3,
#             )
#             plt.plot(
#                 np.arange(1, epoch + 1),
#                 val_rec_list,
#                 color="orange",
#                 linewidth=2,
#                 label="Val Reconstruction",
#                 zorder=2,
#             )
#             plt.plot(
#                 np.arange(1, epoch + 1),
#                 test_rec_list,
#                 color="green",
#                 linewidth=2,
#                 label="Test Reconstruction",
#                 zorder=1,
#             )
#             # Add axis labels
#             plt.xlabel("Epochs")
#             plt.ylabel("Loss")
#             # Add a title (optional)
#             plt.title(f"Training, Validation and Test Reconstruction loss over Epochs ({epoch})")
#             plt.legend()
#             plt.savefig(run_folder / f"Reconstruction{suffix}.jpg")
#             plt.savefig(run_folder / f"Reconstruction{suffix}.pdf")
#             plt.close(recon_plot)

#             # DB Score plot
#             recon_pred_plot = plt.figure()
#             plt.plot(
#                 np.arange(1, epoch + 1),
#                 train_rec_pred_list,
#                 color="steelblue",
#                 linewidth=2,
#                 label="Train Prediction",
#                 zorder=3,
#             )
#             plt.plot(
#                 np.arange(1, epoch + 1),
#                 val_rec_pred_list,
#                 color="orange",
#                 linewidth=2,
#                 label="Val Prediction",
#                 zorder=2,
#             )
#             plt.plot(
#                 np.arange(1, epoch + 1),
#                 test_rec_pred_list,
#                 color="green",
#                 linewidth=2,
#                 label="Test Prediction",
#                 zorder=1,
#             )
#             # Add axis labels
#             plt.xlabel("Epochs")
#             plt.ylabel("Loss")
#             # Add a title (optional)
#             plt.title(f"Training, Validation and Test Prediction loss over Epochs ({epoch})")
#             plt.legend()
#             plt.savefig(run_folder / f"Prediction{suffix}.jpg")
#             plt.savefig(run_folder / f"Prediction{suffix}.pdf")
#             plt.close(recon_pred_plot)

#             # DB Score plot
#             DB_plot = plt.figure()
#             plt.plot(
#                 np.arange(1, epoch + 1),
#                 train_DB_list,
#                 color="steelblue",
#                 linewidth=2,
#                 label="Train DB-score",
#                 zorder=3,
#             )
#             plt.plot(
#                 np.arange(1, epoch + 1),
#                 val_DB_list,
#                 color="orange",
#                 linewidth=2,
#                 label="Val DB-score",
#                 zorder=2,
#             )
#             plt.plot(
#                 np.arange(1, epoch + 1),
#                 test_DB_list,
#                 color="green",
#                 linewidth=2,
#                 label="Test DB-score",
#                 zorder=1,
#             )
#             # Add axis labels
#             plt.xlabel("Epochs")
#             plt.ylabel("DB-Score")
#             # Add a title (optional)
#             plt.title(f"Training, Validation and Test DB-score over Epochs ({epoch})")
#             plt.legend()
#             plt.savefig(run_folder / f"DB_score{suffix}.jpg")
#             plt.savefig(run_folder / f"DB_score{suffix}.pdf")
#             plt.close(DB_plot)

#             plt.close("all")

#         if patience == 0 and early_stopping != 0:
#             print(
#                 f"Training stopped due to early stopping of {early_stopping} epochs with no improvement."
#             )
#             break
#         if model_metric > lowest_metric * 10:
#             print(
#                 f"Training stopped due to high reconstruction error of {model_metric} compared to lowest error of {lowest_metric}."
#             )
#             break

#     # Creating a DataFrame from the lists
#     data = {
#         "train_acc": train_acc_list,
#         "val_acc": val_acc_list,
#         "test_acc": test_acc_list,
#         "train_ce": train_ce_list,
#         "val_ce": val_ce_list,
#         "test_ce": test_ce_list,
#         "train_rec": train_rec_list,
#         "val_rec": val_rec_list,
#         "test_rec": test_rec_list,
#         "train_rec_pred": train_rec_pred_list,
#         "val_rec_pred": val_rec_pred_list,
#         "test_rec_pred": test_rec_pred_list,
#         "train_kl": train_kl_list,
#         "val_kl": val_kl_list,
#         "test_kl": test_kl_list,
#         "train_vol": train_vol_list,
#         "val_vol": val_vol_list,
#         "test_vol": test_vol_list,
#         "train_orth": train_orth_list,
#         "val_orth": val_orth_list,
#         "test_orth": test_orth_list,
#         "train_DB": train_DB_list,
#         "val_DB": val_DB_list,
#         "test_DB": test_DB_list,
#     }
#     df = pd.DataFrame(data)

#     # Saving the DataFrame to a pickle file
#     with open(run_folder / "train_test_metrics.pkl", "wb") as f:
#         pickle.dump(df, f)

#     # save model
#     torch.save(net.state_dict(), run_folder / "last_epoch_model.pth")
#     return df, lowest_metric
