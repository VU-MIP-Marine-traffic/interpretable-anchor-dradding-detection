"""
utils/training.py
-----------------
Utilities for model training including annealing schedules, contrastive loss, and training loop management.
"""

import pickle
import time

import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from utils import plotting  # , clustering


class annealing:
    """
    Annealing schedule for KL and augmentation weights over training.
    Adjusts weights linearly over defined epochs and steps.
    """

    def __init__(
        self,
        epoch_duration,
        steps_per_epoch,
        kl_weight,
        kl_weight_start,
        augment_weight,
        augment_weight_start,
    ):
        super(annealing, self).__init__()

        if epoch_duration > 0:
            self.beta = kl_weight_start
            self.beta_target = kl_weight
            self.kl_weight_step = abs(self.beta_target - self.beta) / (
                epoch_duration * steps_per_epoch
            )

            self.augment_weight = augment_weight_start
            self.augment_target = augment_weight
            self.augment_weight_step = abs(self.augment_target - self.augment_weight) / (
                epoch_duration * steps_per_epoch
            )
        else:
            self.beta = kl_weight
            self.beta_target = kl_weight
            self.kl_weight_step = 0

            self.augment_weight = augment_weight
            self.augment_target = augment_weight
            self.augment_weight_step = 0

    def step(self):
        """
        Increment beta and augmentation weights by one step towards their targets.
        """
        self.beta += self.kl_weight_step
        self.beta = min(self.beta, self.beta_target)

        self.augment_weight = self.update_weight_(
            self.augment_weight, self.augment_weight_step, self.augment_target
        )

    def update_weight_(self, current, step, target):
        """
        Move weight `current` toward `target` by `step` amount, with bounds.
        """
        if current <= target:
            current += step
            current = min(current, target)
        else:
            current -= step
            current = max(current, target)

        return current

    def get_annealing_weights(self):
        """
        Retrieve current beta (KL weight) and augmentation weight.
        Returns:
            tuple: (beta, augment_weight)
        """
        return self.beta, self.augment_weight

    def get_scc_settings(self):
        """
        Return static consistency constraint (SCC) parameters.
        """
        return self.scc_margin, self.scc_method


class contrastive_loss(nn.Module):
    """
    Contrastive loss module for matching similar representations xi and xj.
    Supports optional normalization and temperature scaling.
    """

    def __init__(self, tau=1, normalize=False):
        """
        Initialize contrastive loss.
        Args:
            tau (float): Temperature parameter.
            normalize (bool): If True, normalize feature vectors.
        """
        super(contrastive_loss, self).__init__()
        self.tau = tau
        self.normalize = normalize

    def forward(self, xi, xj):
        """
        Compute contrastive loss between two batches xi and xj.
        Args:
            xi, xj (torch.Tensor): Batches of feature vectors.
        Returns:
            torch.Tensor: Scalar loss value.
        """
        x = torch.cat((xi, xj), dim=0)

        is_cuda = x.is_cuda
        sim_mat = torch.mm(x, x.T)
        if self.normalize:
            sim_mat_denom = torch.mm(
                torch.norm(x, dim=1).unsqueeze(1), torch.norm(x, dim=1).unsqueeze(1).T
            )
            sim_mat = sim_mat / sim_mat_denom.clamp(min=1e-16)

        sim_mat = torch.exp(sim_mat / self.tau)

        if self.normalize:
            sim_mat_denom = torch.norm(xi, dim=1) * torch.norm(xj, dim=1)
            sim_match = torch.exp(torch.sum(xi * xj, dim=-1) / sim_mat_denom / self.tau)
        else:
            sim_match = torch.exp(torch.sum(xi * xj, dim=-1) / self.tau)

        sim_match = torch.cat((sim_match, sim_match), dim=0)

        norm_sum = torch.exp(torch.ones(x.size(0)) / self.tau)
        norm_sum = norm_sum.cuda() if is_cuda else norm_sum
        loss = torch.mean(-torch.log(sim_match / (torch.sum(sim_mat, dim=-1) - norm_sum)))

        return loss


class training:
    """
    Training loop manager to handle epochs, metrics, and model updates.
    Tracks losses, handles checkpointing, and integrates annealing schedules.
    """

    def __init__(
        self,
        num_epochs,
        start_epoch,
        model,
        optimizer,
        scheduler,
        annealing,
        modelName,
        discrete=False,
        augment=False,
        predictor=False,
    ):
        """
        Initialize training state.
        Args:
            num_epochs (int): Total number of training epochs.
            start_epoch (int): Starting epoch index.
            model (nn.Module): Model to train.
            optimizer: Optimizer instance.
            scheduler: Learning rate scheduler.
            annealing (annealing): Annealing schedule object.
            modelName (str): Identifier for saving metrics.
            discrete, augment, predictor (bool): Flags for training modes.
        """
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.num_epochs = num_epochs
        self.epoch = start_epoch
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.annealing = annealing
        self.modelName = modelName
        self.discrete = discrete
        self.augment = augment
        self.predictor = predictor
        self.contras_fn = contrastive_loss(tau=0.5, normalize=True)

        self.loss_function = nn.MSELoss(
            reduction="none"
        )  # Use Mean Square Error for continuos case

        if self.epoch == 0:
            self.loss_tot = []
            self.kl_tot = []
            self.mi_tot = []
            self.augmented_tot = []
            self.recon_tot = []
            self.val_loss_tot = []
            self.val_kl_tot = []
            self.val_mi_tot = []
            self.val_augmented_tot = []
            self.val_recon_tot = []
        else:
            with open("model_comparisons/models/" + self.modelName + "_curves.pkl", "rb") as f:
                curves = pickle.load(f)
            self.loss_tot = curves["loss_tot"]
            self.kl_tot = curves["kl_tot"]
            self.mi_tot = curves["mi_tot"]
            self.augmented_tot = curves["augmented_tot"]
            self.recon_tot = curves["recon_tot"]
            self.val_loss_tot = curves["val_loss_tot"]
            self.val_kl_tot = curves["val_kl_tot"]
            self.val_mi_tot = curves["val_mi_tot"]
            self.val_augmented_tot = curves["val_augmented_tot"]
            self.val_recon_tot = curves["val_recon_tot"]

        self.map_reconError = dict()
        self.activatedBins = None
        self.recon_loss = None

        self.gapstat = None

    def compute_l1_loss(w):
        """
        Compute L1 norm regularization loss for weights.
        """
        return torch.abs(w).sum()

    def compute_l2_loss(w):
        """
        Compute L2 norm regularization loss for weights.
        """
        return torch.square(w).sum()

    def computeSCCLoss(
        self, zs, lengths, margin=1, method="Mean"
    ):  # Static Consistency Constraint. Full tracks
        """
        Compute Static Consistency Constraint (SCC) loss to enforce intra-track consistency.
        Args:
            zs (torch.Tensor): Latent sequences shape (T, batch, dim).
            lengths (torch.Tensor): Actual lengths per sequence.
            margin (float): Margin parameter for loss.
            method (str): Distance computation method ('Mean','Median','MostHard','Random').
        Returns:
            tuple: (losses, positive_distances, negative_distances)
        """
        rand_idx = torch.randperm(len(lengths))

        losses = []
        positive = []
        negative = []
        for index, length in enumerate(lengths):
            tmp = zs[:length, index, :].unsqueeze(0).contiguous()
            pos = torch.cdist(tmp, tmp).mean()

            if method == "MostHard":  # Most hard method
                neg_dists = torch.cat(
                    [
                        torch.cdist(
                            tmp, zs[:length_neg, index_neg, :].unsqueeze(0).contiguous()
                        ).mean((1, 2))
                        for index_neg, length_neg in enumerate(
                            torch.cat([lengths[:index], lengths[index + 1 :]])
                        )
                    ]
                )
                neg = torch.min(neg_dists)
            if method == "Median":
                neg_dists = torch.cat(
                    [
                        torch.cdist(
                            tmp, zs[:length_neg, index_neg, :].unsqueeze(0).contiguous()
                        ).mean((1, 2))
                        for index_neg, length_neg in enumerate(
                            torch.cat([lengths[:index], lengths[index + 1 :]])
                        )
                    ]
                )
                neg = torch.median(neg_dists)
            if method == "Mean":
                neg_dists = torch.cat(
                    [
                        torch.cdist(
                            tmp, zs[:length_neg, index_neg, :].unsqueeze(0).contiguous()
                        ).mean((1, 2))
                        for index_neg, length_neg in enumerate(
                            torch.cat([lengths[:index], lengths[index + 1 :]])
                        )
                    ]
                )
                neg = torch.min(neg_dists)
                neg_dists = (neg_dists < (pos + margin)) * neg_dists  # mask out easy negatives
                neg = (
                    torch.sum(neg_dists) / torch.count_nonzero(neg_dists)
                    if torch.count_nonzero(neg_dists).item() > 0
                    else neg
                )  # Compute average. Make Nan->10000 in case all are easy negatives.
            elif method == "Random":
                neg = torch.cdist(
                    tmp,
                    zs[: lengths[rand_idx[index]], rand_idx[index], :].unsqueeze(0).contiguous(),
                ).mean((1, 2))

            loss = pos - neg + margin

            losses.append(torch.maximum(loss, torch.tensor(0)).unsqueeze(0))
            positive.append(pos.unsqueeze(0))
            negative.append(neg.unsqueeze(0))

        return torch.cat(losses), torch.cat(positive), torch.cat(negative)

    def computeLoss(self, log_px, tar, kl, lengths, augmented_loss):
        """
        Compute combined VAE loss with annealed KL term and optional augmentation loss.
        Args:
            log_px (torch.Tensor): Reconstruction log-likelihood or error.
            tar (torch.Tensor): Target sequences.
            kl (torch.Tensor): KL divergence values per sample.
            lengths (torch.Tensor): Sequence lengths.
            augmented_loss (torch.Tensor): Additional augmentation loss term.
        Returns:
            torch.Tensor: Final loss to backpropagate.
        """
        beta, augment_weight = self.annealing.get_annealing_weights()

        max_len = tar.size(1)
        curmask = (
            torch.arange(max_len, device=self.device)[None, :] < lengths[:, None]
        )  # (batch_size, seq_len)
        if log_px.dim() == 3:  # log_px is a tensor (batch, seq_len, datadim)
            log_px = self.loss_function(log_px, tar) * curmask.unsqueeze(2)
            log_px = torch.sum(torch.sum(log_px, dim=1), dim=1)  # Sum over time and datadim
            log_px = -log_px / lengths  # Take negative to cancel future negative
        elif log_px.dim() == 2:  # log_px is a matrix (batch, seq_len)
            if self.model.__class__.__name__ == "TrAISformer":
                # TrAISformer case: sequence is one shorter due to next-token prediction
                # Need to create mask for seq_len-1 and negate the loss
                effective_lengths = torch.clamp(
                    lengths - 1, min=1
                )  # Ensure at least length 1 to avoid division by zero
                transformer_mask = (
                    torch.arange(max_len - 1, device=self.device)[None, :]
                    < effective_lengths[:, None]
                )
                log_px = log_px * transformer_mask  # Apply shorter mask
                log_px = log_px.sum(dim=1)  # Sum over time
                log_px = (
                    -log_px / effective_lengths
                )  # Negate and normalize by clamped effective length
            else:
                # Regular case for other models
                log_px = log_px * curmask
                log_px = log_px.sum(dim=1)  # Sum over time
                log_px = log_px / lengths

        mi = torch.zeros(1, device=self.device)
        if isinstance(kl, tuple):  # if kl is tuple
            (kl_f, kl_z, mi) = kl
            kl_z = kl_z * curmask
            kl_z = kl_z.sum(dim=1)
            kl = kl_f + kl_z
            kl = kl / lengths
            if mi.dim() > 1:
                mi = mi * curmask
                mi = mi.sum(dim=1)  # Sum over time
                mi = torch.mean(mi / lengths)
        elif kl.dim() == 2:  # if kl is matrix
            kl = kl * curmask
            kl = kl.sum(dim=1)  # Sum over time
            kl = kl / lengths

        loss = log_px - beta * kl
        loss = torch.mean(loss) - mi - augment_weight * augmented_loss

        return -loss, log_px, kl, mi, curmask

    def save_snapshot(self, finished=False):
        """
        Save model and training curves snapshot.
        Args:
            finished (bool): If True, save final model snapshot, else save intermediate.
        """
        trainingCurves = {
            "loss_tot": self.loss_tot,
            "kl_tot": self.kl_tot,
            "mi_tot": self.mi_tot,
            "augmented_tot": self.augmented_tot,
            "recon_tot": self.recon_tot,
            "val_loss_tot": self.val_loss_tot,
            "val_kl_tot": self.val_kl_tot,
            "val_mi_tot": self.val_mi_tot,
            "val_augmented_tot": self.val_augmented_tot,
            "val_recon_tot": self.val_recon_tot,
        }

        if finished:
            torch.save(
                self.model.state_dict(), "model_comparisons/models/" + self.modelName + ".pth"
            )
            with open("model_comparisons/models/" + self.modelName + "_curves.pkl", "wb") as f:
                pickle.dump(trainingCurves, f)
        else:
            torch.save(
                self.model.state_dict(),
                "model_comparisons/models/saved_models/"
                + self.modelName
                + "_"
                + str(self.epoch)
                + ".pth",
            )
            with open(
                "model_comparisons/models/saved_models/" + self.modelName + "_curves.pkl", "wb"
            ) as f:
                pickle.dump(trainingCurves, f)

    def train(self, train_loader, test_loader):
        """
        Execute training loop over defined epochs.
        Args:
            train_loader: DataLoader for training data.
            test_loader: DataLoader for validation data.
        """
        trainset = train_loader.dataset
        train_n = len(trainset)
        testset = test_loader.dataset
        test_n = len(testset)

        for epoch in tqdm(
            range(self.epoch + 1, self.num_epochs + 1), desc="Training Epochs", unit="epoch"
        ):
            self.epoch = epoch

            loss_epoch = 0
            kl_epoch = 0
            mi_epoch = 0
            augmented_epoch = 0
            recon_epoch = 0

            self.model.train()

            for i, (_, _, _, _, lengths, inputs, targets, reversed_inputs) in enumerate(
                train_loader
            ):
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                reversed_inputs = reversed_inputs.to(self.device)

                if self.model.__class__.__name__ == "TrAISformer":
                    logits, loss, loss_tuple = self.model(
                        inputs, with_targets=True, return_loss_tuple=True
                    )
                    # Use tuple losses to keep sequence dimension for proper masking
                    lat_loss, lon_loss, sog_loss, cog_loss = loss_tuple
                    log_px = (
                        lat_loss + lon_loss + sog_loss + cog_loss
                    )  # Shape: (batch_size, seq_len)
                    kl = torch.zeros(
                        1, device=self.device
                    )  # TrAISformer doesn't have KL divergence
                    qz = None  # TrAISformer doesn't have latent variables in the same way
                    _ = None
                else:
                    log_px, kl, qz, _ = self.model(inputs, lengths, targets)

                augmented_loss = torch.zeros(1, device=self.device)
                if self.augment and self.model.__class__.__name__ == "DSAE":
                    _, _, (qf_reversed, qz_reversed), _ = self.model(
                        reversed_inputs, lengths, targets
                    )
                    (qf, qz) = qz
                    augmented_loss = self.contras_fn(qf.mu, qf_reversed.mu)
                elif self.augment and self.model.__class__.__name__ == "VRNN":
                    (qz, zs) = qz
                    zs = torch.stack(zs, dim=0)  # (seq_len, batch, latent_dim)
                    augmented_loss, _, _ = self.computeSCCLoss(zs, lengths.to(self.device))
                elif self.augment and self.model.__class__.__name__ == "TrAISformer":
                    # TrAISformer doesn't currently support augmentation with reversed inputs
                    pass

                tar = targets if self.predictor else inputs
                lengths = (
                    torch.ones(inputs.shape[0], dtype=torch.long) * testset.predictionLength
                    if self.predictor
                    else lengths
                )
                lengths = lengths.to(self.device)
                loss, recon_loss, kl, mi, _ = self.computeLoss(
                    log_px, tar, kl, lengths, augmented_loss.mean()
                )

                self.model.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1)
                # torch.nn.utils.clip_grad_value_(self.model.parameters(), clip_value=1.0)
                self.optimizer.step()

                loss_epoch += loss.item() * len(lengths)
                kl_epoch += torch.sum(kl).item()
                mi_epoch += mi.item()
                augmented_epoch += augmented_loss.sum().item()
                recon_epoch += torch.sum(recon_loss).item()
                # break

            self.loss_tot.append(loss_epoch / train_n)
            self.kl_tot.append(kl_epoch / train_n)
            self.mi_tot.append(mi_epoch / train_n)
            self.augmented_tot.append(augmented_epoch / train_n)
            self.recon_tot.append(recon_epoch / train_n)

            self.evaluate(test_loader)
            self.annealing.step()

            if epoch % 10 == 0:
                self.save_snapshot()

            # Plot progress
            datapoints = np.random.choice(test_n, size=3, replace=False)
            plotting.plot_training(
                (
                    self.loss_tot,
                    self.kl_tot,
                    self.mi_tot,
                    self.recon_tot,
                    self.val_loss_tot,
                    self.val_kl_tot,
                    self.val_mi_tot,
                    self.val_recon_tot,
                ),
                self.model,
                datapoints,
                testset,
                testset.params["binedges"],
                self.device,
                figurename=self.modelName,
            )

            # datapoints = np.random.choice(train_n, size = 3, replace=False)
            # plotting.plot_training((self.loss_tot, self.kl_tot, self.mi_tot, self.recon_tot, self.val_loss_tot, self.val_kl_tot, self.val_mi_tot, self.val_recon_tot), self.model, datapoints, trainset, trainset.params['binedges'], self.device, figurename=self.modelName + '_trainingObs')

            print(
                f"Epoch {self.epoch} of {self.num_epochs} finished. Trainingloss = {self.loss_tot[-1]}. Validationloss = {self.val_loss_tot[-1]}. Mutual Information = {self.val_mi_tot[-1]}. Augmented Inputs Loss = {self.val_augmented_tot[-1]}. Reconloss = {self.val_recon_tot[-1]}"
            )

        self.save_snapshot(finished=True)

    def evaluate(self, test_loader):
        """
        Evaluate model performance on validation set.
        Args:
            test_loader: DataLoader for validation data.
        """
        testset = test_loader.dataset
        test_n = len(testset)
        val_loss = 0
        val_kl = 0
        val_mi = 0
        val_augmented = 0
        val_recon = 0

        self.model.eval()

        for i, (_, _, _, _, lengths, inputs, targets, reversed_inputs) in enumerate(test_loader):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            reversed_inputs = reversed_inputs.to(self.device)

            if self.model.__class__.__name__ == "TrAISformer":
                logits, loss, loss_tuple = self.model(
                    inputs, with_targets=True, return_loss_tuple=True
                )
                # Use tuple losses to keep sequence dimension for proper masking
                lat_loss, lon_loss, sog_loss, cog_loss = loss_tuple
                log_px = lat_loss + lon_loss + sog_loss + cog_loss  # Shape: (batch_size, seq_len)
                kl = torch.zeros(1, device=self.device)  # TrAISformer doesn't have KL divergence
                qz = None  # TrAISformer doesn't have latent variables in the same way
                _ = None
            else:
                log_px, kl, qz, _ = self.model(inputs, lengths, targets, mean_recon=True)

            augmented_loss = torch.zeros(1, device=self.device)
            if self.augment and self.model.__class__.__name__ == "DSAE":
                _, _, (qf_reversed, qz_reversed), _ = self.model(
                    reversed_inputs, lengths, targets, mean_recon=True
                )
                (qf, qz) = qz
                augmented_loss = self.contras_fn(qf.mu, qf_reversed.mu)
            elif self.augment and self.model.__class__.__name__ == "VRNN":
                (qz, zs) = qz
                zs = torch.stack(zs, dim=0)  # (seq_len, batch, latent_dim)
                augmented_loss, _, _ = self.computeSCCLoss(zs, lengths.to(self.device))
            elif self.augment and self.model.__class__.__name__ == "TrAISformer":
                # TrAISformer doesn't currently support augmentation with reversed inputs
                pass

            tar = targets if self.predictor else inputs
            lengths = (
                torch.ones(inputs.shape[0], dtype=torch.long) * testset.predictionLength
                if self.predictor
                else lengths
            )
            lengths = lengths.to(self.device)
            loss, recon_loss, kl, mi, _ = self.computeLoss(
                log_px, tar, kl, lengths, augmented_loss.mean()
            )

            val_loss += loss.item() * len(lengths)
            val_kl += torch.sum(kl).item()
            val_mi += mi.item()
            val_augmented += augmented_loss.sum().item()
            val_recon += torch.sum(recon_loss).item()

        self.val_loss_tot.append(val_loss / test_n)
        self.val_kl_tot.append(val_kl / test_n)
        self.val_mi_tot.append(val_mi / test_n)
        self.val_augmented_tot.append(val_augmented / test_n)
        self.val_recon_tot.append(val_recon / test_n)

    def constuct_logprob_map(self, train_loader):

        self.model.eval()

        trainset = train_loader.dataset
        train_n = len(train_loader.dataset)
        batch_size = train_loader.batch_size

        lat_edges, lon_edges, _, _ = trainset.params["binedges"]

        # Split recon_loss into originating geographical bin
        lat_dim = len(lat_edges) - 1
        lon_dim = len(lon_edges) - 1
        for row in range(lat_dim):
            for col in range(lon_dim):
                self.map_reconError[str(row) + "," + str(col)] = []

        # Loop over training data
        total_batches = len(train_loader)
        total_inference_time = 0.0
        total_train_trajectories = 0
        print(f"Processing {total_batches} training batches for geographical mapping...")
        start_time = time.time()

        for i, (_, _, _, _, lengths, inputs, targets, _) in enumerate(train_loader):
            if i % 50 == 0:  # Progress every 50 batches
                elapsed = time.time() - start_time
                progress = (i + 1) / total_batches
                eta = (elapsed / progress - elapsed) if progress > 0 else 0
                avg_inference_per_traj = (
                    (total_inference_time / total_train_trajectories * 1000)
                    if total_train_trajectories > 0
                    else 0
                )
                print(
                    f"Training map progress: {i+1}/{total_batches} ({progress*100:.1f}%) - "
                    f"Elapsed: {elapsed/60:.1f}min, ETA: {eta/60:.1f}min, "
                    f"Avg inference: {avg_inference_per_traj:.2f}ms/trajectory"
                )

            max_len = targets.shape[1]
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            # Time the forward pass (inference) for training map construction
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            batch_start_time = time.time()

            # Forward pass
            if self.model.__class__.__name__ == "TrAISformer":
                logits, loss, loss_tuple = self.model(
                    inputs, with_targets=True, return_loss_tuple=True
                )
                lat_loss, lon_loss, sog_loss, cog_loss = loss_tuple
                # Use all 4 features (lat+lon+sog+cog) for comprehensive reconstruction loss
                log_px = lat_loss + lon_loss + sog_loss + cog_loss  # Shape: (batch_size, seq_len)
            else:
                log_px, _, _, _ = self.model(inputs, lengths, targets, mean_recon=True)

            torch.cuda.synchronize() if torch.cuda.is_available() else None
            batch_end_time = time.time()
            batch_inference_time = batch_end_time - batch_start_time

            # Accumulate timing statistics
            batch_size = inputs.shape[0]
            total_inference_time += batch_inference_time
            total_train_trajectories += batch_size

            tar = targets if self.predictor else inputs
            lengths = (
                torch.ones(inputs.shape[0], dtype=torch.long) * trainset.predictionLength
                if self.predictor
                else lengths
            )
            lengths = lengths.to(self.device)

            # Get recon loss
            if self.model.__class__.__name__ == "TrAISformer":
                # TrAISformer uses shifted targets, so loss has seq_len-1 timesteps
                effective_max_len = max_len - 1
                effective_lengths = torch.clamp(lengths - 1, min=0)
                curmask = (
                    torch.arange(effective_max_len, device=self.device)[None, :]
                    < effective_lengths[:, None]
                )
            else:
                curmask = (
                    torch.arange(max_len, device=self.device)[None, :] < lengths[:, None]
                )  # (batch_size, seq_len)

            if log_px.dim() == 3:  # log_px is a tensor (batch, seq_len, datadim)
                # log_px = self.loss_function(log_px[:,:,:2],tar[:,:,:2]) * curmask.unsqueeze(2)
                log_px = self.loss_function(log_px, tar) * curmask.unsqueeze(2)
                log_px = torch.sum(log_px, dim=2)  # Sum over datadim
            elif log_px.dim() == 2:  # log_px is a matrix (batch, seq_len)
                log_px = log_px * curmask

            # Move to CPU
            inputs = inputs.detach().cpu().numpy()
            targets = targets.detach().cpu().numpy()
            lengths = lengths.detach().cpu().numpy()
            log_px = log_px.detach().cpu().numpy()

            # Find activated cell and add to map_reconError
            for j, (target, length) in enumerate(zip(targets, lengths)):
                if self.predictor:
                    target = trainset.reconstruct(
                        torch.tensor(target), trainset.params["binedges"]
                    ).numpy()

                # For TrAISformer, adjust target indexing due to shifted sequence
                if self.model.__class__.__name__ == "TrAISformer":
                    effective_length = max(0, length - 1)
                    target_offset = 1  # Start from index 1 since we're predicting next timestep
                else:
                    effective_length = length
                    target_offset = 0

                if target.shape[1] <= 4:  # If we have continous inputs
                    for t in range(effective_length):
                        target_idx = t + target_offset
                        lat_idx = (
                            np.min(
                                [
                                    lat_dim,
                                    np.max(
                                        [
                                            1,
                                            np.digitize(
                                                target[target_idx, 0], lat_edges, right=True
                                            ),
                                        ]
                                    ),
                                ]
                            )
                            - 1
                        )
                        lon_idx = (
                            np.min(
                                [
                                    lon_dim,
                                    np.max(
                                        [
                                            1,
                                            np.digitize(
                                                target[target_idx, 1], lon_edges, right=True
                                            ),
                                        ]
                                    ),
                                ]
                            )
                            - 1
                        )

                        # For TrAISformer, use the adjusted indexing
                        if self.model.__class__.__name__ == "TrAISformer":
                            loss_idx = (
                                t  # log_px has shape (batch_size, seq_len-1), so use t directly
                            )
                        else:
                            loss_idx = t + target_offset
                        self.map_reconError[str(int(lat_idx)) + "," + str(int(lon_idx))].append(
                            log_px[j, loss_idx]
                        )
                else:
                    tmp = np.nonzero(target[:length, :])[1].reshape(
                        length, 4
                    )  # activated bins in target
                    for t in range(effective_length):
                        target_idx = t + target_offset
                        lat_idx = tmp[target_idx, 0]
                        lon_idx = tmp[target_idx, 1] - lat_dim
                        # For TrAISformer, use the adjusted indexing
                        if self.model.__class__.__name__ == "TrAISformer":
                            loss_idx = (
                                t  # log_px has shape (batch_size, seq_len-1), so use t directly
                            )
                        else:
                            loss_idx = t + target_offset
                        self.map_reconError[str(int(lat_idx)) + "," + str(int(lon_idx))].append(
                            log_px[j, loss_idx]
                        )

        # Print final training map inference timing summary
        avg_train_inference_time = (
            total_inference_time / total_train_trajectories if total_train_trajectories > 0 else 0
        )
        print("Training map construction completed.")
        print("Training Inference Timing Summary:")
        print(f"  Total inference time: {total_inference_time:.4f} seconds")
        print(f"  Total trajectories: {total_train_trajectories}")
        print(f"  Average inference time per trajectory: {avg_train_inference_time*1000:.4f} ms")
        print(
            f"  Training inference throughput: {total_train_trajectories/total_inference_time:.2f} trajectories/second"
        )

    def create_dummy_map_reconErrors(self, train_loader):
        """Create a dummy map for testing purposes without processing full training data"""
        print("Creating dummy geographical map for testing...")

        trainset = train_loader.dataset
        lat_edges, lon_edges, _, _ = trainset.params["binedges"]
        lat_dim = len(lat_edges) - 1
        lon_dim = len(lon_edges) - 1

        # Initialize empty map
        for row in range(lat_dim):
            for col in range(lon_dim):
                # Add some dummy values so the outlier detection doesn't crash
                self.map_reconError[str(row) + "," + str(col)] = [
                    0.1,
                    0.2,
                    0.15,
                ]  # Dummy reconstruction errors

        print(f"Created dummy map with {lat_dim}x{lon_dim} geographical bins")

    def evaluate_testset_reconErrors(self, test_loader):

        self.model.eval()

        testset = test_loader.dataset
        maxLength = int(testset.predictionLength) if self.predictor else testset.maxLength
        test_n = len(test_loader.dataset)
        batch_size = test_loader.batch_size

        lat_edges, lon_edges, _, _ = testset.params["binedges"]
        lat_dim = len(lat_edges) - 1
        lon_dim = len(lon_edges) - 1

        # Loop over testing data
        self.activatedBins = np.zeros((test_n, maxLength, 2))
        self.recon_loss = np.zeros((test_n, maxLength))
        j = 0

        # Inference timing variables
        total_inference_time = 0.0
        total_trajectories = 0
        inference_times = []

        print(f"Starting evaluation: dataset size = {test_n}, batch_size = {batch_size}")
        print(
            f"Initialized arrays: recon_loss shape = {self.recon_loss.shape}, activatedBins shape = {self.activatedBins.shape}"
        )
        print(f"Expected to process {test_n} samples total")

        for i, (_, _, _, _, lengths, inputs, targets, _) in enumerate(test_loader):
            max_len = targets.shape[1]
            actual_batch_size = inputs.shape[0]  # Get actual batch size for this batch
            endIndex = j + actual_batch_size  # Use actual batch size instead of nominal batch_size

            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            # Time the forward pass (inference)
            (
                torch.cuda.synchronize() if torch.cuda.is_available() else None
            )  # Ensure GPU ops are complete
            start_time = time.time()

            # Forward pass
            if self.model.__class__.__name__ == "TrAISformer":
                logits, loss, loss_tuple = self.model(
                    inputs, with_targets=True, return_loss_tuple=True
                )
                lat_loss, lon_loss, sog_loss, cog_loss = loss_tuple
                # Use all 4 features (lat+lon+sog+cog) for comprehensive reconstruction loss
                log_px = lat_loss + lon_loss + sog_loss + cog_loss  # Shape: (batch_size, seq_len)
            else:
                log_px, _, _, _ = self.model(inputs, lengths, targets, mean_recon=True)

            (
                torch.cuda.synchronize() if torch.cuda.is_available() else None
            )  # Ensure GPU ops are complete
            end_time = time.time()

            # Record timing
            batch_inference_time = end_time - start_time
            total_inference_time += batch_inference_time
            total_trajectories += actual_batch_size
            inference_times.append(
                batch_inference_time / actual_batch_size
            )  # Per trajectory time for this batch

            tar = targets if self.predictor else inputs
            lengths = (
                torch.ones(inputs.shape[0], dtype=torch.long) * testset.predictionLength
                if self.predictor
                else lengths
            )
            lengths = lengths.to(self.device)

            # Get recon loss
            if self.model.__class__.__name__ == "TrAISformer":
                # TrAISformer uses shifted targets, so loss has seq_len-1 timesteps
                effective_max_len = max_len - 1
                effective_lengths = torch.clamp(lengths - 1, min=0)
                curmask = (
                    torch.arange(effective_max_len, device=self.device)[None, :]
                    < effective_lengths[:, None]
                )
            else:
                curmask = (
                    torch.arange(max_len, device=self.device)[None, :] < lengths[:, None]
                )  # (batch_size, seq_len)

            if log_px.dim() == 3:  # log_px is a tensor (batch, seq_len, datadim)
                log_px = self.loss_function(log_px, tar) * curmask.unsqueeze(2)
                log_px = torch.sum(log_px, dim=2)  # Sum over datadim
            elif log_px.dim() == 2:  # log_px is a matrix (batch, seq_len)
                log_px = log_px * curmask

            # Move to CPU
            inputs = inputs.detach().cpu().numpy()
            targets = targets.detach().cpu().numpy()
            lengths = lengths.detach().cpu().numpy()
            log_px = log_px.detach().cpu().numpy()

            # Find activated cell and add to recon_loss
            if self.model.__class__.__name__ == "TrAISformer":
                # For TrAISformer, log_px has shape (batch_size, seq_len-1)
                self.recon_loss[j:endIndex, 1:max_len] = log_px  # Assign to positions 1 to max_len
            else:
                self.recon_loss[j:endIndex, :max_len] = log_px

            for target, length in zip(targets, lengths):
                if self.predictor:
                    target = testset.reconstruct(
                        torch.tensor(target), testset.params["binedges"]
                    ).numpy()

                # For TrAISformer, adjust target indexing due to shifted sequence
                if self.model.__class__.__name__ == "TrAISformer":
                    effective_length = max(0, length - 1)
                    target_offset = 1  # Start from index 1 since we're predicting next timestep
                else:
                    effective_length = length
                    target_offset = 0

                if target.shape[1] <= 4:  # If we have continous inputs
                    for t in range(effective_length):
                        target_idx = t + target_offset
                        lat_idx = (
                            np.min(
                                [
                                    lat_dim,
                                    np.max(
                                        [
                                            1,
                                            np.digitize(
                                                target[target_idx, 0], lat_edges, right=True
                                            ),
                                        ]
                                    ),
                                ]
                            )
                            - 1
                        )
                        lon_idx = (
                            np.min(
                                [
                                    lon_dim,
                                    np.max(
                                        [
                                            1,
                                            np.digitize(
                                                target[target_idx, 1], lon_edges, right=True
                                            ),
                                        ]
                                    ),
                                ]
                            )
                            - 1
                        )
                        self.activatedBins[j, t + target_offset, 0] = lat_idx
                        self.activatedBins[j, t + target_offset, 1] = lon_idx
                    j += 1
                else:
                    self.activatedBins[
                        j, target_offset : target_offset + effective_length, :
                    ] = np.nonzero(target[target_offset : target_offset + effective_length, :])[
                        1
                    ].reshape(
                        effective_length, 4
                    )[
                        :, :2
                    ]  # activated bins in target
                    self.activatedBins[j, target_offset : target_offset + effective_length, 1] = (
                        self.activatedBins[j, target_offset : target_offset + effective_length, 1]
                        - lat_dim
                    )
                    j += 1

        # Print inference timing results
        avg_inference_time = (
            total_inference_time / total_trajectories if total_trajectories > 0 else 0
        )
        print(f"Completed evaluation: processed {j} samples out of {test_n} expected")
        print("Inference Timing Results:")
        print(f"  Total inference time: {total_inference_time:.4f} seconds")
        print(f"  Total trajectories: {total_trajectories}")
        print(f"  Average inference time per trajectory: {avg_inference_time*1000:.4f} ms")
        print(f"  Min inference time per trajectory: {min(inference_times)*1000:.4f} ms")
        print(f"  Max inference time per trajectory: {max(inference_times)*1000:.4f} ms")
        print(
            f"  Inference throughput: {total_trajectories/total_inference_time:.2f} trajectories/second"
        )

        if j != test_n:
            print(
                f"ERROR: Mismatch between processed samples ({j}) and expected samples ({test_n})"
            )
            print("This will cause dimension mismatch errors later!")
            print(f"recon_loss shape: {self.recon_loss.shape}")
            print(f"activatedBins shape: {self.activatedBins.shape}")

            # Trim arrays to actual processed samples to prevent errors
            print(f"Trimming arrays to {j} samples...")
            self.recon_loss = self.recon_loss[:j]
            self.activatedBins = self.activatedBins[:j]
            print(
                f"After trimming - recon_loss shape: {self.recon_loss.shape}, activatedBins shape: {self.activatedBins.shape}"
            )

    def saveMapReconErrors(self):
        output = {
            "test_recon_loss": self.recon_loss,
            "test_activiatedBins": self.activatedBins,
            "train_map_reconError": self.map_reconError,
        }

        filename = "model_comparisons/outliers/mapReconError_" + self.modelName + ".pkl"
        with open(filename, "wb") as f:
            pickle.dump(output, f, protocol=4)

        print("Saved Map Recon Errors")

    def loadMapReconErrors(self):
        filename = "model_comparisons/outliers/mapReconError_" + self.modelName + ".pkl"
        with open(filename, "rb") as f:
            data = pickle.load(f)

        self.recon_loss = data["test_recon_loss"]
        self.activatedBins = data["test_activiatedBins"]
        self.map_reconError = data["train_map_reconError"]

    def getLatentRepresentations(self, data_loader):

        self.model.eval()

        dataset = data_loader.dataset
        maxLength = int(dataset.predictionLength) if self.predictor else dataset.maxLength
        n = len(dataset)
        batch_size = data_loader.batch_size

        latentDim = (
            self.model.encoder_recurrent_shape
            if self.model.__class__.__name__ == "seq2seq"
            else self.model.latent_shape
        )
        if self.model.__class__.__name__ == "VRNN":
            latentMatrix = np.zeros((n, maxLength, latentDim))
        elif self.model.__class__.__name__ == "TrAISformer":
            # For TrAISformer, we'll use the final transformer embeddings as a representation
            latentMatrix = np.zeros((n, self.model.n_embd))  # Using embedding dimension
        else:
            latentMatrix = np.zeros((n, latentDim))

        for i, (_, _, _, _, lengths, inputs, targets, _) in enumerate(data_loader):
            max_len = torch.max(lengths).item()
            endIndex = (batch_size * (i + 1)) if (batch_size * (i + 1)) <= n else n

            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            lengths = lengths.to(self.device)

            # Forward pass
            if self.model.__class__.__name__ == "TrAISformer":
                logits, loss = self.model(inputs, with_targets=True)
                # For TrAISformer, use mean-pooled logits as a representation
                qz = logits.mean(dim=1)  # Average over sequence length
            else:
                _, _, qz, _ = self.model(inputs, lengths, targets)

            if self.model.__class__.__name__ == "TrAISformer":
                latentMatrix[(batch_size * i) : endIndex, :] = qz.detach().cpu().numpy()
            elif isinstance(qz, tuple):  # If qz is a list of distributions
                (qz, _) = qz
                latentMatrix[(batch_size * i) : endIndex, :max_len, :] = (
                    torch.cat([dist.mu.unsqueeze(1) for dist in qz], dim=1).detach().cpu().numpy()
                )
            elif torch.is_tensor(qz):  # If qz is a tensor
                latentMatrix[(batch_size * i) : endIndex, :] = qz.detach().cpu().numpy()
            else:  # else it is a diagonal gaussian distribution
                latentMatrix[(batch_size * i) : endIndex, :] = qz.mu.detach().cpu().numpy()

        return latentMatrix

    def KmeanClusterLatents(self, train_loader, test_loader):

        self.model.eval()

        # self.gapstat = clustering.gapStat()

        for i, (_, _, _, _, lengths, inputs, targets, _) in enumerate(train_loader):

            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            lengths = lengths.to(self.device)
            max_len = int(torch.max(lengths).item())

            # Forward pass
            if self.model.__class__.__name__ == "TrAISformer":
                logits, loss = self.model(inputs, with_targets=True)
                # For TrAISformer, use mean-pooled logits as a representation
                qz = logits.mean(dim=1)  # Average over sequence length
            else:
                _, _, qz, _ = self.model(inputs, lengths, targets)

            if self.model.__class__.__name__ == "TrAISformer":
                latentMatrix = qz.detach().cpu().numpy()
            elif isinstance(qz, tuple):  # If qz is a list of distributions
                (qz, _) = qz
                latentMatrix = torch.cat([dist.mu.unsqueeze(1) for dist in qz], dim=1)

                # reshape data to (n_samples X seq_len, n_features)
                latentMatrix = [
                    latentMatrix[i, :length, :].reshape(-1, latentMatrix.shape[2])
                    for i, length in enumerate(lengths)
                ]
                latentMatrix = torch.cat(latentMatrix, dim=0).detach().detach().cpu().numpy()
            else:
                latentMatrix = qz.mu.detach().cpu().numpy()

            self.gapstat.partial_fit(latentMatrix)

        K, K_index = self.gapstat.determineOptimalK()

        testset = test_loader.dataset
        test_n = len(test_loader.dataset)
        batch_size = test_loader.batch_size

        val_cluster_predictions = (
            np.empty((test_n, testset.maxLength))
            if self.model.__class__.__name__ == "VRNN"
            else np.empty(test_n)
        )
        val_cluster_predictions.fill(np.nan)

        for i, (_, _, _, _, lengths, inputs, targets, _) in enumerate(test_loader):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            lengths = lengths.to(self.device)
            max_len = int(torch.max(lengths).item())
            endIndex = (batch_size * (i + 1)) if (batch_size * (i + 1)) <= test_n else test_n

            # Forward pass
            if self.model.__class__.__name__ == "TrAISformer":
                logits, loss = self.model(inputs, with_targets=True)
                # For TrAISformer, use mean-pooled logits as a representation
                qz = logits.mean(dim=1)  # Average over sequence length
            else:
                _, _, qz, _ = self.model(inputs, lengths, targets)

            if self.model.__class__.__name__ == "TrAISformer":
                latentMatrix = qz.detach().cpu().numpy()
                val_cluster_predictions[(batch_size * i) : endIndex] = self.gapstat.predict(
                    latentMatrix, None, K_index
                )
            elif isinstance(qz, tuple):  # If qz is a list of distributions
                (qz, _) = qz
                latentMatrix = torch.cat([dist.mu.unsqueeze(1) for dist in qz], dim=1)

                # reshape data to (n_samples X seq_len, n_features)
                latentMatrix = [
                    latentMatrix[i, :length, :].reshape(-1, latentMatrix.shape[2])
                    for i, length in enumerate(lengths)
                ]
                latentMatrix = torch.cat(latentMatrix, dim=0).detach().detach().cpu().numpy()
                val_cluster_predictions[(batch_size * i) : endIndex, :max_len] = (
                    self.gapstat.predict(latentMatrix, lengths, K_index)
                )
            else:
                latentMatrix = qz.mu.detach().cpu().numpy()
                val_cluster_predictions[(batch_size * i) : endIndex] = self.gapstat.predict(
                    latentMatrix, lengths, K_index
                )

        return val_cluster_predictions

    def benchmark_inference_timing(self, test_loader, num_warmup_batches=0, num_timing_batches=1):
        """
        Dedicated method for benchmarking pure inference timing without other computations.

        Args:
            test_loader: DataLoader with test data
            num_warmup_batches: Number of batches to run for GPU warmup (default: 5)
            num_timing_batches: Number of batches to use for timing measurement (default: 20)
        """
        self.model.eval()

        print("Starting dedicated inference timing benchmark...")
        print(f"Warmup batches: {num_warmup_batches}, Timing batches: {num_timing_batches}")

        # Warmup phase
        print("Warming up GPU...")
        with torch.no_grad():
            for i, (_, _, _, _, lengths, inputs, targets, _) in enumerate(test_loader):
                if i >= num_warmup_batches:
                    break

                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                if self.model.__class__.__name__ == "TrAISformer":
                    _ = self.model(inputs, with_targets=True, return_loss_tuple=True)
                else:
                    _ = self.model(inputs, lengths, targets, mean_recon=True)

        # Timing phase
        print("Starting timing measurements...")
        inference_times = []
        total_trajectories = 0

        with torch.no_grad():
            for i, (_, _, _, _, lengths, inputs, targets, _) in enumerate(test_loader):
                if i >= num_timing_batches:
                    break

                batch_size = inputs.shape[0]
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                # Synchronize before timing
                torch.cuda.synchronize() if torch.cuda.is_available() else None
                start_time = time.time()

                # Pure inference
                if self.model.__class__.__name__ == "TrAISformer":
                    _ = self.model(inputs, with_targets=True, return_loss_tuple=True)
                else:
                    _ = self.model(inputs, lengths, targets, mean_recon=True)

                # Synchronize after inference
                torch.cuda.synchronize() if torch.cuda.is_available() else None
                end_time = time.time()

                batch_time = end_time - start_time
                inference_times.append(batch_time)
                total_trajectories += batch_size

                if (i + 1) % 5 == 0:
                    avg_so_far = sum(inference_times) / len(inference_times)
                    print(
                        f"  Batch {i+1}/{num_timing_batches}: {batch_time*1000:.2f}ms for {batch_size} trajectories "
                        f"({batch_time/batch_size*1000:.2f}ms per trajectory)"
                    )

        # Calculate statistics
        total_time = sum(inference_times)
        avg_batch_time = total_time / len(inference_times)
        avg_per_trajectory = total_time / total_trajectories
        min_batch_time = min(inference_times)
        max_batch_time = max(inference_times)

        print("\nInference Timing Benchmark Results:")
        print(f"  Batches processed: {len(inference_times)}")
        print(f"  Total trajectories: {total_trajectories}")
        print(f"  Total inference time: {total_time:.4f} seconds")
        print(f"  Average time per batch: {avg_batch_time*1000:.4f} ms")
        print(f"  Average time per trajectory: {avg_per_trajectory*1000:.4f} ms")
        print(f"  Min batch time: {min_batch_time*1000:.4f} ms")
        print(f"  Max batch time: {max_batch_time*1000:.4f} ms")
        print(f"  Throughput: {total_trajectories/total_time:.2f} trajectories/second")
        print(f"  Model: {self.model.__class__.__name__}")

        return {
            "avg_per_trajectory_ms": avg_per_trajectory * 1000,
            "throughput_per_second": total_trajectories / total_time,
            "total_trajectories": total_trajectories,
            "total_time_seconds": total_time,
            "batch_times": inference_times,
        }
