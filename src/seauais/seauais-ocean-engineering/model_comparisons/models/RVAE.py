import torch
from torch import Tensor, nn
from torch.distributions import Distribution


class ReparameterizedDiagonalGaussian(Distribution):
    """
    A distribution `N(y | mu, sigma I)` compatible with the reparameterization trick given `epsilon ~ N(0, 1)`.
    """

    def __init__(self, mu: Tensor, sigma: Tensor):
        assert (
            mu.shape == sigma.shape
        ), f"Tensors `mu` : {mu.shape} and ` log_sigma` : {sigma.shape} must be of the same shape"
        self.mu = mu
        self.sigma = sigma.exp()

    def sample_epsilon(self) -> Tensor:
        r"""`$\eps$ ~ N(0, I)`"""
        return torch.empty_like(self.mu).normal_()

    def sample(self) -> Tensor:
        """sample `z ~ N(z | mu, sigma)` (without gradients)"""
        with torch.no_grad():
            return self.rsample()

    def rsample(self) -> Tensor:
        """sample `z ~ N(z | mu, sigma)` (with the reparameterization trick)"""
        return self.mu + self.sigma * self.sample_epsilon()

    def log_prob(self, z: Tensor) -> Tensor:
        """return the log probability: log `p(z)`"""
        dist = torch.distributions.Normal(self.mu, self.sigma)
        return dist.log_prob(z)


class RVAE(nn.Module):

    def __init__(
        self,
        input_shape,
        latent_shape,
        recurrent_shape,
        device,
        numEncoderLayers=3,
        numDecoderLayers=2,
        discrete=False,
    ):
        super(RVAE, self).__init__()
        self.input_shape = input_shape
        self.latent_shape = latent_shape
        self.recurrent_shape = recurrent_shape
        self.numEncoderLayers = numEncoderLayers
        self.numDecoderLayers = numDecoderLayers
        self.device = device
        self.discrete = discrete

        self.rnnEncoder = nn.GRU(
            input_size=input_shape,
            hidden_size=self.recurrent_shape,
            num_layers=self.numEncoderLayers,
            bidirectional=True,
            batch_first=True,
        )
        self.fcEncoder = nn.Sequential(
            nn.BatchNorm1d(2 * self.numEncoderLayers * self.recurrent_shape),
            nn.Linear(2 * self.numEncoderLayers * self.recurrent_shape, 2 * self.latent_shape),
        )

        self.rnnDecoder = nn.GRU(
            input_size=input_shape,
            hidden_size=self.recurrent_shape,
            num_layers=self.numDecoderLayers,
            batch_first=False,
        )
        self.fcDecoder = nn.Sequential(
            nn.Linear(self.latent_shape, self.numDecoderLayers * self.recurrent_shape),
            nn.Tanh(),
            nn.BatchNorm1d(self.numDecoderLayers * self.recurrent_shape),
        )

        self.DecoderPredictor = nn.Sequential(
            nn.Linear(self.numDecoderLayers * self.recurrent_shape, self.input_shape)
        )

        # define the parameters of the prior, chosen as p(z) = N(0, I)
        self.register_buffer("prior_params", torch.zeros(torch.Size([1, 2 * self.latent_shape])))

    def prior(self, batch_size):
        """return the distribution `p(z)`"""
        prior_params = self.prior_params.expand(batch_size, *self.prior_params.shape[-1:])
        mu, log_sigma = prior_params.chunk(2, dim=-1)

        # return the distribution `p(z)`
        return ReparameterizedDiagonalGaussian(mu, log_sigma)

    def posterior(self, x, lengths, sigma_min=0.0, raw_sigma_bias=0.5):

        x = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )  # Make a packed sequence so h_t is the last hidden state accounted for varying length
        _, h_t = self.rnnEncoder(x)  # h_t is (2*numEncoderLayers, batch_size, recurrent_shape)

        out = self.fcEncoder(
            h_t.permute(1, 0, 2).reshape(-1, 2 * self.numEncoderLayers * self.recurrent_shape)
        )

        mu, log_sigma = out.chunk(2, dim=-1)

        return ReparameterizedDiagonalGaussian(mu, log_sigma)

    def generative(self, input_, hidden):

        _, hidden = self.rnnDecoder(input_, hidden)
        out = self.DecoderPredictor(
            hidden.permute(1, 0, 2)
            .reshape(-1, self.numDecoderLayers * self.recurrent_shape)
            .contiguous()
        )

        return out, hidden

    def forward(self, inputs, lengths, targets, mean_recon=False):

        batch_size, seq_len, datadim = inputs.shape

        qz = self.posterior(inputs, lengths)
        pz = self.prior(batch_size)

        z = qz.mu if mean_recon else qz.rsample()

        generative_input = torch.zeros(batch_size, self.input_shape, device=self.device)
        hidden = self.fcDecoder(z).reshape(
            self.numDecoderLayers, -1, self.recurrent_shape
        )  # hidden is (numDecoderLayers, batch_size, recurrent_shape)
        recons = []
        for t in range(seq_len):
            generative_input, hidden = self.generative(generative_input.unsqueeze(0), hidden)
            recons.append(generative_input)

        log_qz = qz.log_prob(z).sum(dim=1)  # Sum over dimension
        log_pz = pz.log_prob(z).sum(dim=1)  # Sum over dimension
        kl = log_qz - log_pz

        return torch.stack(recons, dim=1), kl, qz, torch.stack(recons, dim=1)
