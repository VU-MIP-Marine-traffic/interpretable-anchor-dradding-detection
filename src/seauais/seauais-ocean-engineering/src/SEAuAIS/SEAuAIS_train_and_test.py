"""Training and evaluation loops for SEAuAIS without prediction head."""

# Imports
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from SEAuAIS.helper_functions import pantype_kinematic_loss

# Check for MPS (Metal Performance Shaders) on Apple Silicon
if torch.backends.mps.is_available() and False:
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    print("PYTORCH_ENABLE_MPS_FALLBACK =", os.getenv("PYTORCH_ENABLE_MPS_FALLBACK"))
    device = torch.device("mps")
    print("Using MPS backend on Apple Silicon")
# Check for GPUs
elif torch.cuda.is_available():
    # Check for ROCm (AMD GPU)
    if torch.version.hip:
        device = torch.device(
            "cuda"
        )  # On ROCm, 'cuda' is used, but PyTorch uses HIP under the hood
        print("Using ROCm (AMD GPU)")
    # Check for CUDA (NVIDIA GPU)
    else:
        device = torch.device("cuda")
        print("Using CUDA backend (NVIDIA GPU)")
# Fallback to CPU if no GPU is available
else:
    device = torch.device("cpu")
    print("Using CPU backend")


def _train_or_test(
    is_elim: bool,
    v_factor: float,
    model: torch.nn.Module,
    coefs: Optional[Dict[str, float]] = None,
    proto_loss_weights: Optional[Dict[str, float]] = None,
    is_train: bool = False,
    is_warmup: bool = False,
    optimizer: Optional[torch.optim.Optimizer] = None,
    dataloader: Optional[torch.utils.data.DataLoader] = None,
) -> Tuple[
    float,
    float,
    float,
    float,
    float,
    np.ndarray,
    np.ndarray,
    float,
    np.ndarray,
    float,
]:
    """
    Train or test the model based on the provided parameters.

    Parameters
    ----------
    is_elim : bool
        Indicates whether to use elimination in the model.
    v_factor : float
        Scaling factor for volume loss.
    model : torch.nn.Module
        The PyTorch model to be trained or tested.
    coefs : dict
        Dictionary containing coefficients for different loss terms.
    proto_loss_weights : dict
        Dictionary containing weights for pantype loss terms.
    is_train : bool
        Flag to determine if the function is in training mode.
    is_warmup : bool, optional
        Flag to indicate if the model is in warmup phase, by default False.
    optimizer : torch.optim.Optimizer, optional
        Optimizer for training, required if is_train is True.
    dataloader : torch.utils.data.DataLoader, optional
        DataLoader providing batches of data for training or testing.

    Returns
    -------
    tuple
        A tuple containing:
        - Accuracy of the model.
        - Average classification loss.
        - Average reconstruction loss.
        - Average KL divergence loss.
        - Average volumetric loss.
        - Concatenated similarity scores.
        - Concatenated latent representations.
        - Average orthogonality loss.
        - Concatenated reconstruction loss distributions.
        - Average pantype loss.
    """

    sim_score_list = []
    z_list = []
    recon_loss_list = []
    # is_train = optimizer is not None
    # start = time.time()
    n_examples = 0
    n_correct = 0
    n_batches = 0
    total_cross_entropy = 0
    total_recons_loss = 0
    total_kl_loss = 0
    total_vol_loss = 0
    total_orth_loss = 0
    total_proto_loss = 0

    # class_volume_loss_list = list(torch.zeros(model.num_classes))
    model.to(device)
    for batch, label in dataloader:
        input = batch.to(device)
        target = label.to(device)

        grad_req = torch.enable_grad() if is_train else torch.no_grad()
        with grad_req:
            # Model
            (
                output,
                decoded,
                _,
                kl_loss,
                vol_loss,
                sim_scores,
                z,
                orth_loss,
                volume_loss_list,
            ) = model(input, target, is_train, is_elim, is_warmup)

            # Calculating classificaiton loss
            cross_entropy = torch.nn.functional.cross_entropy(output, target)

            # Calculating reconstruction loss
            recons = (
                torch.nn.functional.mse_loss(decoded, input, reduction="sum") / (input != 0).sum()
            )

            # Creating classification predictions
            _, predicted = torch.max(output.data, 1)

            # Calculating losses
            n_correct += (predicted == target).sum().item()  # Accuracy
            total_cross_entropy += cross_entropy.item()  # Classification loss
            total_recons_loss += recons.item()  # Reconstruction loss
            total_kl_loss += 0 if is_warmup else kl_loss.item()  # KL-loss
            total_vol_loss += 0 if is_warmup else vol_loss.item()  # Volumetric loss for pantypes
            total_orth_loss += (
                0 if is_warmup else orth_loss.item()
            )  # Orthogonality loss for pantypes

            # Combining metrics to one list
            sim_score_list.append(sim_scores.cpu().detach().numpy())
            z_list.append(z.cpu().detach().numpy())

            # Reconstruction error distribution
            rec_loss = (input - decoded) ** 2
            rec_loss[input == 0] = 0
            recon_loss_list.append(rec_loss.cpu().detach().numpy())

            # Total number of instances
            n_examples += target.size(0)

            # For averaging across batches
            n_batches += 1

        # compute gradient and do SGD step
        if is_train:
            pantypes = model.get_pantype_decoded_unstandardized()
            proto_phys_loss = pantype_kinematic_loss(
                pantypes,
                model.class_stds,
                model.LandGrid,
                proto_loss_weights,
                sample_interval=2 * 60,
            )
            total_proto_loss += proto_phys_loss.item()

            if coefs is not None:
                loss = (
                    coefs["crs_ent"] * cross_entropy
                    + coefs["recon"] * recons
                    + coefs["kl"] * kl_loss
                    + coefs["vol"] * vol_loss * v_factor
                    + coefs["orth"] * orth_loss
                    + coefs["proto"] * proto_phys_loss
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Detach tensors to avoid memory leaks
        del (
            input,
            target,
            output,
            decoded,
            predicted,
            sim_scores,
            z,
            kl_loss,
            vol_loss,
            orth_loss,
            volume_loss_list,
        )
        torch.cuda.empty_cache()

    # end = time.time()

    #  print('\ttime: \t{0}'.format(end -  start))
    #  print('\tcross ent: \t{0}'.format(total_cross_entropy / n_batches))
    #   print('\trecons: \t{0}'.format(total_recons_loss / n_batches))
    #  print('\tKL: \t{0}'.format(total_kl_loss / n_batches))
    #   print('\taccu: \t\t{0}%'.format(n_correct / n_examples * 100))
    #  print('\tVol Loss: \t\t{0}'.format(total_vol_loss / n_batches))
    #  print('\tOrth Loss: \t\t{0}'.format(total_orth_loss / n_batches))
    # print(type(class_volume_loss_list))
    # t = np.array(class_volume_loss_list) / n_batches
    # Optionally print volume loss pr class
    #    print('--- Volume Loss ---')
    #    for i in range(len(t)):
    #        print(f'Class {i}: {t[i]}')
    #    print('-------------------')

    return (
        n_correct / n_examples,
        total_cross_entropy / n_batches,
        total_recons_loss / n_batches,
        total_kl_loss / n_batches,
        total_vol_loss / n_batches,
        np.concatenate(sim_score_list, axis=0),
        np.concatenate(z_list, axis=0),
        total_orth_loss / n_batches,
        np.concatenate(recon_loss_list, axis=0),
        total_proto_loss / n_batches,
    )


def train(
    is_elim: bool,
    v_factor: float,
    model: torch.nn.Module,
    proto_loss_weights: Dict[str, float],
    coefs: Dict[str, float],
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    is_warmup: bool = False,
) -> Tuple[
    float,
    float,
    float,
    float,
    float,
    np.ndarray,
    np.ndarray,
    float,
    np.ndarray,
    float,
]:
    """
    Train the given model using the specified parameters.

    Parameters
    ----------
    is_elim : bool
        Indicates whether to use elimination in the model.
    v_factor : float
        Scaling factor for volume loss.
    model : torch.nn.Module
        The PyTorch model to be trained.
    coefs : dict
        Dictionary containing coefficients for different loss terms.
    proto_loss_weights : dict
        Dictionary containing weights for pantype loss terms.
    dataloader : torch.utils.data.DataLoader
        DataLoader providing batches of data for training.
    optimizer : torch.optim.Optimizer
        Optimizer for training the model.
    is_warmup : bool, optional
        Flag to indicate if the model is in warmup phase, by default False.

    Returns
    -------
    tuple
        A tuple containing various metrics and losses from the training process.
    """
    model.train()
    return _train_or_test(
        is_elim,
        v_factor,
        model,
        coefs,
        proto_loss_weights,
        is_train=True,
        is_warmup=is_warmup,
        optimizer=optimizer,
        dataloader=dataloader,
    )


def test(
    is_elim: bool,
    v_factor: float,
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
) -> Tuple[
    float,
    float,
    float,
    float,
    float,
    np.ndarray,
    np.ndarray,
    float,
    np.ndarray,
    float,
]:
    """
    Test the model using the provided parameters.

    Parameters
    ----------
    is_elim : bool
        Indicates whether to use elimination in the model.
    v_factor : float
        Scaling factor for volume loss.
    model : torch.nn.Module
        The PyTorch model to be tested.
    dataloader : torch.utils.data.DataLoader
        DataLoader providing batches of data for testing.

    Returns
    -------
    tuple
        A tuple containing various metrics and losses from the testing process.
    """
    model.eval()
    return _train_or_test(
        is_elim, v_factor, model, is_train=False, optimizer=None, dataloader=dataloader
    )
