"""Model definition for SEAuAIS architectures."""

# Imports
# from numpy.linalg import det
import math
import os
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn

from SEAuAIS.helper_functions import LandGridMask

# Check for MPS (Metal Performance Shaders) on Apple Silicon
# Some function are not implemented for MPS (as of April 2025), therefore it is set to False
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


def define_model(params: Dict[str, Any]) -> nn.Module:
    """
    Function for generating the SEAuAIS model

    Parameters
    ----------
    params : 'dictionary'
        Dictionary of parameters for the model

    Returns
    ---------
    net : 'pytorch model'
        The returned initialized model

    """

    # Parameters
    n_features = params["n_features"]
    latent = params["latent_dim"]
    seq_len = params["seq_len"]
    pred_len = params["pred_len"]
    n_layers = params["n_layers"]
    n_heads = params["n_heads"]
    dim_feedforward = params["dim_feedforward"]
    dropout_rate = params["dropout_rate"] if params["dropout_rate"] else 0
    activation_function = params["activation_function"] if params["activation_function"] else None

    # batch_size       = params['batch_size']
    num_classes = params["num_classes"]
    num_pantypes = params["num_pantypes"]
    network_mode = params["network_mode"]
    means = torch.tensor(params["means"], device=device)
    stds = torch.tensor(params["stds"], device=device)

    d_model = n_features
    padding_value = 0

    transformer_decoder = False

    # View helper class used for CNN layers. Not currently used.
    class View(nn.Module):
        """
        A custom PyTorch module that reshapes input tensors.

        Attributes:
            shape (tuple): The target shape for the input tensor.

        Methods:
            forward(x): Reshapes the input tensor `x` to the specified shape.
        """

        def __init__(self, shape):
            super().__init__()
            self.shape = (shape,)

        def forward(self, x):
            return x.view(*self.shape)

    # Positional encoding class used in transformer version of network
    class PositionalEncoding(nn.Module):
        """
        Implements positional encoding for input sequences in a transformer model.

        This module adds positional information to input embeddings to enable
        the model to capture the order of the sequence. The positional encodings
        are computed using sine and cosine functions of different frequencies.

        Attributes:
            dropout (nn.Dropout): Dropout layer applied to the output.
            pe (torch.Tensor): Precomputed positional encodings.

        Args:
            d_model (int): The dimension of the model.
            max_len (int): The maximum length of the input sequences.

        Methods:
            forward(x): Adds positional encodings to the input tensor and applies dropout.
        """

        def __init__(self, d_model, max_len):
            super().__init__()
            self.dropout = nn.Dropout(p=0.0)

            # Compute positional encodings once in log space
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
            )
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term[: pe.shape[1] // 2])
            pe = pe.unsqueeze(0)  # Add batch dimension
            self.register_buffer("pe", pe)

        def forward(self, x):
            x = x + self.pe[:, : x.size(1)]
            return self.dropout(x)

    class SEAuAIS(nn.Module):
        """
        SEAuAIS is a neural network model designed for sequence prediction and classification tasks.

        This model utilizes pantype-based learning and supports both transformer and fully connected
        network architectures. It includes mechanisms for pantype elimination and volume loss
        calculation to enhance learning efficiency. The model is capable of encoding input sequences
        into a latent space and decoding them back, with optional prediction capabilities.

        Methods:
            encoder(x, mask): Encodes input tensor using the specified network mode.
            decoder(z, mask, x): Decodes latent space representation to reconstruct input.
            reparameterize(mu, logVar): Samples from a normal distribution using reparameterization trick.
            distance_2_similarity(distances): Converts distances to similarity scores.
            forward(x, y, is_train, is_elim, is_warmup): Performs a forward pass through the model.
            volume_loss(): Computes the volume loss for the model.
            orth_loss(): Computes the orthogonality loss for pantype vectors.
            calc_sim_scores(z): Calculates similarity scores between input and pantypes.
            kl_divergence_nearest(mu, logVar, nearest_pt, sim_scores, y, is_elim): Computes KL divergence loss.
            get_pantype_decoded(): Returns decoded pantype vectors.
            get_pantype_decoded_unstaderdized(): Returns unstandardization decoded pantype vectors.
            get_pantype_classes(): Returns decoded pantype classes.
            get_pantypes(): Returns pantype vectors.
            pred_class(x): Predicts class labels for input data.
            set_last_layer_incorrect_connection(incorrect_strength): Sets weights for incorrect connections.
            initialize_LandGridMask(): Initializes LandGridMask for land loss calculation of pantypes.
            initialize_class_stds(): Initializes target standard deviations for each class for std_loss for pantypes.
            _initialize_weights(): Initializes weights of the model.
        """

        def __init__(self):
            """
            Initializes the SEAuAIS model.

            Attributes:
                pantype_shape (tuple): Shape of the pantype vectors.
                num_pantypes (int): Number of pantypes.
                num_classes (int): Number of classes.
                epsilon (float): Small constant for numerical stability.
                seq_len (int): Length of the input sequence.
                pred_len (int): Length of the prediction sequence.
                d_model (int): Dimension of the model.
                padding_value (int): Value used for padding sequences.
                means (torch.Tensor): Mean values for normalization.
                stds (torch.Tensor): Standard deviation values for normalization.
                pantype_class_identity (torch.Tensor): Identity matrix for pantype classes.
                num_pantypes_per_class (int): Number of pantypes per class (num_pantypes/num_classes).
                pantype_vectors (nn.Parameter): Initialize random values for pantype vectors.
                ones (nn.Parameter): Tensor of ones with the shape of pantype vectors.
                last_layer (nn.Linear): Linear layer for classification.
                proto_class (np.ndarray): Array indicating class of each pantype.
                protos_pr_class (np.ndarray): Number of pantypes per class.
                pos_encoder (PositionalEncoding): Positional encoding module.
                encoder_layer (nn.TransformerEncoderLayer): Transformer encoder layer.
                features (nn.Module): Encoder features module.
                encoder_projection (nn.Linear): Linear layer for encoder projection for transformer architecture.
                decoder_projection (nn.Linear): Linear layer for decoder projection for transformer architecture.
                decoder_layers (nn.Module): Decoder layers module.
                decoder_trans (nn.TransformerDecoder): Transformer decoder module.
                decoder_pred_layers (nn.Sequential): Decoder layers for prediction.

            Raises:
                ValueError: If the number of pantypes is not divisible by the number of classes.
            """
            super().__init__()
            self.pantype_shape = (num_pantypes, latent)
            self.num_pantypes = num_pantypes
            self.num_classes = num_classes
            self.epsilon = 1e-4
            self.seq_len = seq_len  # 361
            self.pred_len = pred_len  #
            self.d_model = d_model  # 4
            self.padding_value = padding_value  # 0
            self.means = means
            self.stds = stds

            self.pantype_class_identity = torch.zeros(self.num_pantypes, self.num_classes).to(
                device
            )

            self.num_pantypes_per_class = self.num_pantypes // self.num_classes
            print(self.num_pantypes)
            print(self.num_classes)
            for j in range(self.num_pantypes):
                self.pantype_class_identity[j, j // self.num_pantypes_per_class] = 1

            self.pantype_vectors = nn.Parameter(
                torch.randn(self.pantype_shape), requires_grad=True
            )
            self.ones = nn.Parameter(torch.ones(self.pantype_shape), requires_grad=False)

            self.last_layer = nn.Linear(
                self.num_pantypes, self.num_classes, bias=False
            )  # do not use bias

            # Creating a modifiable pantype class identifier vector for keeping track of indicies during elimination
            K = self.num_classes  # number of classes
            M = int(self.num_pantypes / self.num_classes)  # number of protos pr class
            proto_class = np.zeros(self.num_pantypes)
            for k in range(K):
                for m in range(M):
                    proto_class[k * M + m] = k
            self.proto_class = proto_class

            self.protos_pr_class = np.zeros(K)
            for k in range(K):
                self.protos_pr_class[k] = sum(self.pantype_class_identity[:, k])

            # Positional encoding
            self.pos_encoder = PositionalEncoding(d_model, seq_len)
            if network_mode == "transformer":
                # Transformer encoder
                self.encoder_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=n_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout_rate,
                    activation=activation_function,
                    batch_first=True,
                )

                self.features = nn.TransformerEncoder(self.encoder_layer, num_layers=n_layers)
                self.encoder_projection = nn.Linear(seq_len * d_model, latent * 2)

                # FC decoder
                if transformer_decoder:
                    # Projection from latent space
                    self.decoder_projection = nn.Linear(latent, (seq_len + pred_len) * d_model)
                    # Transformer Decoder
                    self.decoder_layers = nn.TransformerDecoderLayer(
                        d_model=d_model,
                        nhead=n_heads,
                        dim_feedforward=dim_feedforward,
                        dropout=dropout_rate,
                        activation=activation_function,
                        batch_first=True,
                    )
                    self.decoder_trans = nn.TransformerDecoder(
                        self.decoder_layers, num_layers=n_layers
                    )
                else:
                    self.decoder_layers = nn.Sequential(
                        nn.Linear(latent, latent),
                        nn.ReLU(),
                        nn.Linear(latent, latent * 2),
                        nn.ReLU(),
                        nn.Linear(latent * 2, latent * 4),
                        nn.ReLU(),
                        nn.Linear(latent * 4, (seq_len + pred_len) * d_model),
                    )

            if network_mode == "fc":
                # Fully connected layers
                # FC encoder

                input_dim = seq_len * d_model

                # n_layers = None

                if False:  # Variable number og layers
                    # Calculate the size reduction for each layer
                    # Calculate proportional step size
                    step = (input_dim - latent) / (n_layers - 1)

                    # Create sizes for encoder, decreasing proportionally from input_dim to latent_dim
                    encode_sizes = [int(input_dim - i * step) for i in range(n_layers)]
                    decode_sizes = encode_sizes[::-1]  # Mirror encoder for decoder
                    encode_sizes[-1] *= 2

                    features = []
                    decoder_layers = []
                    for i in range(n_layers - 1):
                        features.append(nn.Linear(encode_sizes[i], encode_sizes[i + 1]))

                        decoder_layers.append(nn.Linear(decode_sizes[i], decode_sizes[i + 1]))

                        if i != n_layers - 1:
                            features.append(nn.ReLU())
                            features.append(nn.BatchNorm1d(encode_sizes[i + 1]))

                            decoder_layers.append(nn.ReLU())
                            decoder_layers.append(nn.BatchNorm1d(decode_sizes[i + 1]))

                        # Combine encoder and decoder into Sequential modules
                        self.features = nn.Sequential(*features)
                        self.decoder_layers = nn.Sequential(*decoder_layers)

                else:
                    self.features = nn.Sequential(
                        nn.Linear(input_dim, latent * 4),
                        nn.ReLU(),
                        # nn.SiLU(),
                        # nn.BatchNorm1d(512),
                        nn.Linear(latent * 4, latent * 2),
                        nn.ReLU(),
                        # nn.SiLU(),
                        # nn.BatchNorm1d(256),
                        nn.Linear(latent * 2, latent),
                        nn.ReLU(),
                        # nn.SiLU(),
                        # nn.BatchNorm1d(128),
                        nn.Linear(latent, latent * 2),
                    )

                    # FC decoder
                    self.decoder_layers = nn.Sequential(
                        nn.Linear(latent, latent),
                        nn.ReLU(),
                        # nn.SiLU(),
                        # nn.BatchNorm1d(128),
                        nn.Linear(latent, latent * 2),
                        nn.ReLU(),
                        # nn.SiLU(),
                        # nn.BatchNorm1d(256),
                        nn.Linear(latent * 2, latent * 4),
                        nn.ReLU(),
                        # nn.SiLU(),
                        # nn.BatchNorm1d(512),
                        nn.Linear(latent * 4, input_dim),
                    )
                    # Inlcudes a pred layer for prediciton if set
                    if pred_len > 0:
                        self.decoder_pred_layers = nn.Sequential(
                            nn.Linear(latent, latent),
                            nn.ReLU(),
                            # nn.SiLU(),
                            # nn.BatchNorm1d(128),
                            nn.Linear(latent, latent * 2),
                            nn.ReLU(),
                            # nn.SiLU(),
                            # nn.BatchNorm1d(256),
                            nn.Linear(latent * 2, latent * 4),
                            nn.ReLU(),
                            # nn.SiLU(),
                            # nn.BatchNorm1d(512),
                            nn.Linear(latent * 4, pred_len * d_model),
                        )

            self._initialize_weights()

        def encoder(self, x: torch.Tensor, mask: torch.Tensor):
            """
            Encodes the input tensor using either a fully connected (FC) or transformer-based encoder
            depending on the network mode.

            Args:
                x (torch.Tensor): The input tensor to be encoded.
                mask (torch.Tensor): The mask tensor used for padding in the transformer encoder.

            Returns:
                torch.Tensor: The encoded representation of the input tensor.
            """
            if network_mode == "fc":
                # FC encoder
                batch_size = x.size(0)
                x_flat = x.view(batch_size, -1)
                encoded = self.features(x_flat)

            if network_mode == "transformer":
                # Transformer encoder
                # Add positional encoding for the encoder input
                encoded_before = self.pos_encoder(x)

                # Transformer encoder
                encoded = self.features(src=encoded_before, src_key_padding_mask=mask)

                # Flatten and project to latent space
                batch_size = encoded.size(0)

                # Transpose encoded back to [batch_size, seq_len, n_features]
                encoded = encoded.reshape(batch_size, -1)  # (batch_size, dim * seq_len)
                encoded = self.encoder_projection(
                    encoded
                )  # project to latent space (batch_size, latent_dim)

            return encoded

        def decoder(
            self, z: torch.Tensor, mask: torch.Tensor = None, x: torch.Tensor = None
        ) -> torch.Tensor:
            """
            Decoder function for the SEAuAIS model.

            Parameters
            ----------
            z : torch.Tensor
                Latent space representation.
            mask : torch.Tensor
                Mask to identify padding values.

            Returns
            -------
            x_hat : torch.Tensor
                Reconstructed output from the decoder.
            """
            if network_mode == "fc" or transformer_decoder is False:
                # ==== Fully connected decoder ====
                x_hat = self.decoder_layers(z)
                # reshape from [batch, seq_len * n_dim] to [batch, seq_len, n_dim]
                # x_hat = x_hat.reshape(x_hat.shape[0], self.seq_len+self.pred_len, self.d_model)
                x_hat = x_hat.reshape(x_hat.shape[0], self.seq_len, self.d_model)

                if self.pred_len > 0:
                    x_pred = self.decoder_pred_layers(z)
                    x_pred = x_pred.reshape(x_pred.shape[0], self.pred_len, self.d_model)
                else:
                    x_pred = None
                # ==============================

            if network_mode == "transformer" and transformer_decoder is True:
                # ==== Transformer decoder ====
                z_projected = self.decoder_projection(z)
                z_projected = z_projected.reshape(
                    z.shape[0], self.seq_len + self.pred_len, self.d_model
                )
                # z = z.reshape(z.shape[0], self.seq_len, self.d_model)
                # Apply positional encoding to the target sequence for the decoder
                z_projected = self.pos_encoder(
                    z_projected
                )  # Apply positional encoding to the decoder input
                # Reshape z to allow it to be fed as input to decoder with batch_first = False
                x_hat = self.decoder_trans(tgt=x, memory=z_projected, tgt_key_padding_mask=mask)
                # x_hat = decoded
                # ==============================

            if mask is not None:
                # extended_mask = torch.cat([mask, torch.zeros((mask.shape[0], self.pred_len), dtype=torch.bool)], dim=1)
                # Reinsert the padded values to ensure they don't affect the reconstruction loss
                # Expand the mask to match the output shape
                expanded_mask = mask.unsqueeze(-1).expand_as(x_hat)

                # Create a tensor of padding values with the same shape as x_hat
                padding_tensor = torch.full_like(x_hat, self.padding_value)

                # Replace the values at the masked positions with the original padding values
                x_hat = torch.where(expanded_mask, padding_tensor, x_hat)
            if pred_len > 0:
                return x_hat, x_pred
            else:
                return x_hat

        def reparameterize(self, mu: torch.Tensor, logVar: torch.Tensor) -> torch.Tensor:
            """
            Reparameterizes the input mu and logVar by sampling from a normal distribution.

            Args:
                mu (torch.Tensor): Mean of the distribution.
                logVar (torch.Tensor): Log variance of the distribution.

            Returns:
                torch.Tensor: Reparameterized sample from the distribution.
            """
            # Reparameterization takes in the input mu and logVar and sample the mu + std * eps
            std = torch.exp(logVar / 2)
            eps = torch.randn_like(std)
            return mu + std * eps

        def distance_2_similarity(self, distances: torch.Tensor) -> torch.Tensor:
            """
            Calculates the similarity from distances using the formula:
            log((distances + 1) / (distances + self.epsilon))

            Args:
                distances (torch.Tensor): Tensor containing distances between points.

            Returns:
                torch.Tensor: Tensor representing similarities based on the input distances.
            """
            return torch.log((distances + 1) / (distances + self.epsilon))

        def forward(
            self,
            x: torch.Tensor,
            y: torch.Tensor = None,
            is_train: bool = True,
            is_elim: bool = False,
            is_warmup: bool = False,
        ):
            """
            Forward pass of the model.

            Args:
                x (torch.Tensor): Input tensor.
                y (torch.Tensor, optional): Target tensor. Defaults to None.
                is_train (bool, optional): Flag indicating if the model is in training mode. Defaults to True.
                is_elim (bool, optional): Flag indicating if pantypes are eliminated during training. Defaults to False.

            Returns:
                tuple: Tuple containing model outputs including predictions, decoded output, losses, similarity scores, latent space representation, and other metrics.
            """
            # Create a mask where the padding values are identified
            # Create a source mask to ignore padding values
            padding_value = 0
            mask = (x == padding_value).all(dim=-1)

            # Calculate encoded values
            encoded = self.encoder(x, mask)

            mu = encoded[:, :latent]  # Shape [batch_size,d]
            logVar = encoded[:, latent:].clamp(np.log(1e-8), -np.log(1e-8))  # Shape [batch_size,d]

            # Only reparameterize if training
            if is_train:
                z = self.reparameterize(mu, logVar)
            else:
                z = mu

            sim_scores = self.calc_sim_scores(z)  # Shape [batch_size,N_protos]
            pantypes_of_correct_class = torch.t(self.pantype_class_identity[:, y]).to(device)

            if is_elim is True:  # if pantypes are elliminated during training.
                # List of lists with correct indicies for each obs in batch
                index_pantypes_of_correct_class = []
                for target in y:
                    index_pantypes_of_correct_class.append(
                        list(np.where(self.proto_class == int(target))[0])
                    )

                # List of lists with unequal length to numpy array padded with zeros.
                # This is used during the KL-loss
                b = np.zeros(
                    [
                        len(index_pantypes_of_correct_class),
                        len(max(index_pantypes_of_correct_class, key=lambda x: len(x))),
                    ]
                )
                for i, j in enumerate(index_pantypes_of_correct_class):
                    b[i][0 : len(j)] = j
                index_pantypes_of_correct_class = b
                # index_pantypes.. stores the index of the pantypes that are associated with each obs in batch.
                # This is a list of lists to take into account that each class can have different number of protos.
                # I.e. [[ 0,  1,  2],[45, 46]...] for the first two obs, if class of i=1 has 3 protos and i=2 has 2 protos.

                kl_loss = (
                    0
                    if is_warmup
                    else self.kl_divergence_nearest(
                        mu, logVar, index_pantypes_of_correct_class, sim_scores, y, is_elim
                    )
                )
                volume_loss, volume_loss_list = 0, 0 if is_warmup else self.volume_loss()
                orth_loss = 0 if is_warmup else self.orth_loss()
                out = self.last_layer(sim_scores)

            if is_elim is False:
                """
                if device.type == "mps":
                    #Shape: torch.Size([640]) I.e. batch size * M (batch size = 128 and M = 5)
                    #index_pantypes_of_correct_class = (pantypes_of_correct_class == 1).nonzero(as_tuple=True)[1]
                    pantypes_of_correct_class_cpu = pantypes_of_correct_class.to("cpu")
                    index_pantypes_of_correct_class = (pantypes_of_correct_class_cpu == 1).nonzero(as_tuple=True)[1]
                    index_pantypes_of_correct_class = index_pantypes_of_correct_class.to("mps")  # Move back to MPS if necessary
                else:
                    #Shape: torch.Size([640]) I.e. batch size * M (batch size = 128 and M = 5)
                    # For CUDA or CPU, you can perform the operation as usual
                    index_pantypes_of_correct_class = (pantypes_of_correct_class == 1).nonzero(as_tuple=True)[1]
                """
                # Shape: torch.Size([640]) I.e. batch size * M (batch size = 128 and M = 5)
                index_pantypes_of_correct_class = (pantypes_of_correct_class == 1).nonzero(
                    as_tuple=True
                )[1]

                # Shape: torch.Size([128, 5])
                index_pantypes_of_correct_class = index_pantypes_of_correct_class.view(
                    x.shape[0], self.num_pantypes_per_class
                )
                # index_pantypes.. stores the index of the M pantypes that are associated with each obs in batch.
                # I.e. [[ 0,  1,  2,  3,  4],[45, 46, 47, 48, 49]...] for the first two obs in batch of class 0 and 9.
                kl_loss = (
                    0
                    if is_warmup
                    else self.kl_divergence_nearest(
                        mu, logVar, index_pantypes_of_correct_class, sim_scores, y, is_elim
                    )
                )
                volume_loss, volume_loss_list = (0, 0) if is_warmup else self.volume_loss()
                orth_loss = 0 if is_warmup else self.orth_loss()
                out = self.last_layer(sim_scores)

            if self.pred_len > 0:
                decoded, decoded_pred = self.decoder(z=z, mask=mask, x=x)
            else:
                decoded = self.decoder(z=z, mask=mask, x=x)
                decoded_pred = None

            return (
                out,
                decoded,
                decoded_pred,
                kl_loss,
                volume_loss,
                sim_scores,
                z,
                orth_loss,
                volume_loss_list,
            )

        def volume_loss(self):
            """
            Calculate the volume loss for the model based on the pantype vectors and similarity kernels.

            Returns:
                the average volume loss and a list of volume losses for each class.
            """
            vol_loss = 0
            vol_loss_list = []
            for k in range(self.num_classes):
                # ========= Linear Kernal Funtion =======
                p_k = self.pantype_vectors[
                    np.where(self.proto_class == k)[0]
                ]  # Selecting the pantypes for class k
                p_k = (
                    p_k.T
                )  # To form the parallelotope over the M pantypes we need the dimension to be [d x M]
                L = p_k.T @ p_k  # Creating the L-ensemble (similarity kernel)
                # Optional scaling of the L-ensemble to avoid the volume exploding if using M > 15 protos pr class
                scale_factor = 1  # Use 0.1 at 20 protos pr class.
                L = L * scale_factor

                volume = torch.sqrt(torch.linalg.det(L))  # the volume of the class
                # Handle unsupported operation on MPS
                """
                if device.type == "mps":
                    # Move tensor to CPU for the determinant calculation
                    L_cpu = L.to("cpu")
                    volume = torch.sqrt(torch.linalg.det(L_cpu))  # Perform the operation on CPU
                    volume = volume.to("mps")  # Move the result back to MPS
                else:
                    # Perform the operation on CUDA or CPU directly
                    volume = torch.sqrt(torch.linalg.det(L))
                """
                vol_loss += 1 / volume  # converting to loss - i.e. minimize the inverse volume
                # vol_loss = torch.tensor(0) #If vol loss scaling of 0 potentially use this to avoid NaNs in volume computation

                vol_loss_list.append(1 / volume)  # Saving list of volume loss for each class
                # =======================================

                # ========= Radial Basis Funtion =======
                # Optionally use another similarity kerne, such as the RBF kernel.
            #            c =1.0 / p_k.shape[0]
            #            c = 1.0 / 5
            #            c=1.0
            #            L = torch.exp(-c*torch.square(torch.norm((p_k.T.unsqueeze(1)-p_k.T), dim=2, p=2))) # RBF kernel
            #            volume = torch.sqrt(torch.linalg.det(L)) # the volume of the class
            #            vol_loss += 1/volume # converting to loss - i.e. minimize the inverse volume
            # =======================================
            # return torch.tensor(0) , [0]

            return vol_loss / self.num_classes, vol_loss_list

        def orth_loss(self) -> torch.Tensor:
            """
            Calculate the orthogonality loss for the pantype vectors.

            Returns:
            torch.Tensor: The calculated orthogonality loss normalized by the number of classes.
            """
            s_loss = 0
            for k in range(self.num_classes):
                p_k = self.pantype_vectors[
                    np.where(self.proto_class == k)[0]
                ]  # Selecting the pantypes for class k
                p_k_mean = torch.mean(p_k, dim=0)
                p_k_2 = p_k - p_k_mean
                p_k_dot = p_k_2 @ p_k_2.T
                s_matrix = p_k_dot - (torch.eye(p_k.shape[0]).to(device))
                s_loss += torch.norm(s_matrix, p=2)
            return s_loss / self.num_classes

        def calc_sim_scores(self, z: torch.Tensor) -> torch.Tensor:
            """
            Calculate similarity scores between input tensor z and pantype vectors.

            Parameters:
            - self: the object instance
            - z (torch.Tensor): input tensor of shape (batch_size, features)

            Returns:
            - sim_scores (torch.Tensor): similarity scores between z and pantype vectors
            """
            d = torch.cdist(
                z.contiguous(), self.pantype_vectors.contiguous(), p=2
            )  # Batch size x pantypes
            sim_scores = self.distance_2_similarity(d)
            return sim_scores

        def kl_divergence_nearest(
            self,
            mu: torch.Tensor,
            logVar: torch.Tensor,
            nearest_pt: np.array,
            sim_scores: torch.Tensor,
            y: torch.Tensor,
            is_elim: bool,
        ) -> torch.Tensor:
            """
            Calculate the KL divergence loss between distributions for nearest pantypes and observed data.
            Args:
                mu (torch.Tensor): Mean of the distribution.
                logVar (torch.Tensor): Log variance of the distribution.
                nearest_pt (torch.Tensor): Index of nearest pantypes for each observation in the batch.
                sim_scores (torch.Tensor): Similarity scores between observations and pantypes.
                y (torch.Tensor): Class labels for observations.
                is_elim (bool): Flag indicating whether to use pantype elimination version.
            Returns:
                torch.Tensor: KL divergence loss.
            """
            # Nearest pt is the index of pantypes for each obs in batch. Shape: torch.Size([128, 5])
            # Pantype_Vectors has Shape: [n_protos,d], for example [50,256]
            # Sim_scores: Shape [128,50]

            if is_elim is False:
                kl_loss = torch.zeros(sim_scores.shape).to(
                    device
                )  # kl loss shape [batch size, n_protos] i.e. [128,50]
                # Construct diagonal covariance matrix for q(z|x) using logVar
                # The diagonal covariance matrix has elements exp(logVar) for each dimension
                # cov_matrix = torch.diag_embed(torch.exp(logVar / 2))
                for i in range(
                    self.num_pantypes_per_class
                ):  # looping over the M pantypes each obs can belong to.
                    p = torch.distributions.Normal(mu, torch.exp(logVar / 2))
                    # Multivariate
                    # p = torch.distributions.MultivariateNormal(mu, cov_matrix)
                    # p_v is 1 of the pantypes in the class that each obs in batch can belong to. We loop over all M pantypes.
                    p_v = self.pantype_vectors[
                        nearest_pt[:, i], :
                    ]  # shape [batch size,d] i.e. [128,256]
                    q = torch.distributions.Normal(p_v, torch.ones(p_v.shape).to(device))
                    # Multivariate
                    # q = torch.distributions.MultivariateNormal(p_v, torch.eye(p_v.shape[-1]).to(device))
                    kl = torch.mean(
                        torch.distributions.kl.kl_divergence(p, q), dim=1
                    )  # shape[128] mean KL over shape [128,256]
                    # Multivariate
                    # kl = torch.distributions.kl.kl_divergence(p, q).mean()
                    # kl_loss is inserted for each obs to the i'th proto. We loop over all M protos.
                    # The kl_loss for all other pantypes than the correct class is set to zero.
                    kl_loss[np.arange(sim_scores.shape[0]), nearest_pt[:, i]] = (
                        kl  # Shape [128,50]
                    )
            if is_elim is True:
                # ========= Pantype elimination version =======
                kl_loss = torch.zeros(sim_scores.shape).to(
                    device
                )  # kl loss shape [batch size, n_protos] i.e. [128,50]
                for k in range(self.num_classes):
                    if sum(y == k) > 0:
                        for i in range(int(self.protos_pr_class[k])):
                            p = torch.distributions.Normal(
                                mu[y == k], torch.exp(logVar / 2)[y == k]
                            )
                            p_v = self.pantype_vectors[nearest_pt[y == k, i], :]
                            q = torch.distributions.Normal(p_v, torch.ones(p_v.shape).to(device))
                            kl = torch.mean(torch.distributions.kl.kl_divergence(p, q), dim=1)
                            kl_loss[
                                np.arange(sim_scores.shape[0])[y == k], nearest_pt[y == k, i]
                            ] = kl
                # ========= Pantype elimination version =======

            kl_loss = kl_loss * sim_scores
            mask = kl_loss > 0  # only the kl_loss associated with the correct class.
            kl_loss = torch.sum(kl_loss, dim=1) / (
                torch.sum(sim_scores * mask, dim=1)
            )  # normalizing the sim_scores
            kl_loss = torch.mean(kl_loss)
            return kl_loss

        def get_pantype_decoded(self) -> torch.Tensor:
            """
            Get the decoded pantype vectors using the reconstructor.

            Returns:
                torch.Tensor: The decoded pantype vectors.
            """
            return self.decoder(self.pantype_vectors)

        def get_pantype_decoded_unstandardized(self) -> torch.Tensor:
            """
            Get the decoded pantype vectors using the reconstructor.

            Returns:
                torch.Tensor: The decoded pantype vectors.
            """
            return self.decoder(self.pantype_vectors) * self.stds + self.means

        def get_pantype_classes(self) -> torch.Tensor:
            """
            Return the pantype classes by decoding the pantype vectors using the reconstructor.

            Returns:
                torch.Tensor: Decoded pantype classes.
            """
            return torch.tanh(self.decoder(self.pantype_vectors))

        def get_pantypes(self) -> torch.Tensor:
            """
            Returns the pantype vectors stored in the object.

            Returns:
                torch.Tensor: The pantype vectors.
            """
            return self.pantype_vectors

        def get_prototypes(self) -> torch.Tensor:
            """
            Backward compatibility method for get_pantypes.
            Returns the pantype vectors stored in the object.

            Returns:
                torch.Tensor: The pantype vectors.
            """
            return self.get_pantypes()

        def get_pantype_decoded(self) -> torch.Tensor:  # noqa: F811
            """
            Get the decoded pantype vectors using the reconstructor.

            Returns:
                torch.Tensor: The decoded pantype vectors.
            """
            return self.decoder(self.pantype_vectors)

        def get_prototype_decoded(self) -> torch.Tensor:
            """
            Backward compatibility method for get_pantype_decoded.
            Returns the decoded pantype vectors.

            Returns:
                torch.Tensor: The decoded pantype vectors.
            """
            return self.get_pantype_decoded()

        def load_state_dict(self, state_dict, strict=True):
            """
            Override load_state_dict to handle backward compatibility for parameter names.
            """
            # Handle backward compatibility for prototype_vectors -> pantype_vectors
            if "prototype_vectors" in state_dict and "pantype_vectors" not in state_dict:
                state_dict["pantype_vectors"] = state_dict.pop("prototype_vectors")

            return super().load_state_dict(state_dict, strict)

        def pred_class(self, x: torch.Tensor):
            """
            Predicts the class label for the input data x.

            Parameters:
            - x: Input data tensor

            Returns:
            - out: Predicted class label
            - sim_scores: Similarity scores used for prediction
            """
            conv_features = self.features(x)

            mu = conv_features[:, :latent]
            z = mu

            sim_scores = self.calc_sim_scores(z)

            out = self.last_layer(sim_scores)

            return out, sim_scores

        def set_last_layer_incorrect_connection(self, incorrect_strength: float) -> None:
            """
            Set the weights of the last layer based on correct and incorrect connections.

            Args:
                incorrect_strength (float): The strength of the incorrect connection. If -0.5, input -0.5.
            """
            positive_one_weights_locations = torch.t(self.pantype_class_identity)
            negative_one_weights_locations = 1 - positive_one_weights_locations

            correct_class_connection = 1
            incorrect_class_connection = incorrect_strength
            self.last_layer.weight.data.copy_(
                correct_class_connection * positive_one_weights_locations
                + incorrect_class_connection * negative_one_weights_locations
            )

        def initialize_LandGrid(
            self,
            polygon_area: str,
            grid_resolution: float = 0.001,
            ne_resolution: str = "10m",
            data_dir: str = os.getcwd(),
            use_cache: bool = True,
            n_decimals: int = 1,
        ) -> None:
            """
            Initialize the LandGridMask object with the specified parameters.

            Args:
                polygon_area (str): Path to the polygon area file.
                grid_resolution (float, optional): Resolution of the grid. Defaults to 0.01.
                ne_resolution (str, optional): Resolution of the Natural-Earth data. Defaults to '10m'.
                data_dir (str, optional): Directory for data storage. Defaults to os.getcwd().
                use_cache (bool, optional): Flag to use cached data. Defaults to True.
                n_decimals (int, optional): Number of decimal places for rounding. Defaults to 1.
            """
            self.LandGrid = LandGridMask(
                polygon_area=polygon_area,
                device=device,
                grid_resolution=grid_resolution,
                ne_resolution=ne_resolution,
                data_dir=data_dir,
                use_cache=use_cache,
                n_decimals=n_decimals,
            )

        def initialize_class_stds(self, class_stds: torch.Tensor) -> None:
            """
            Initialize the standard deviations for each class.

            Args:
                class_stds (torch.Tensor): Standard deviations for each class.
            """
            self.class_stds = torch.tensor(class_stds, device=device)

        def _initialize_weights(self):
            for m in self.features.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.uniform_(m.weight, -0.08, 0.08)

                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

                elif isinstance(m, nn.Linear):
                    nn.init.uniform_(m.weight, -0.08, 0.08)

                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

            for m in self.decoder_layers.modules():
                if isinstance(m, nn.ConvTranspose2d):
                    nn.init.uniform_(m.weight, -0.08, 0.08)

                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

                elif isinstance(m, nn.Linear):
                    nn.init.uniform_(m.weight, -0.08, 0.08)

                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

            self.set_last_layer_incorrect_connection(incorrect_strength=-0.5)

    # Instantiate the model
    net = SEAuAIS().to(device)
    return net
