"""
The denoising network: predicts the noise added to an image at timestep t.

Architecture (a small MLP, time-conditioned the way DDPM conditions its
U-Net — inject a timestep embedding into a hidden layer via addition):

    x (64,) ---> Dense(64->128) ---+
                                     (+) --> ReLU --> Dense(128->128) --> ReLU --> Dense(128->64) --> predicted noise
    t ---> sinusoidal_embed(32) --> Dense(32->128) --> ReLU --> Dense(128->128) --+

Every layer's backward pass is written out explicitly (chain rule by hand),
rather than relying on autograd. See tests/test_nn_gradients.py for a
finite-difference check confirming these gradients are correct.
"""

import numpy as np

from .nn import Dense, ReLU, he_init


def sinusoidal_embedding(timesteps: np.ndarray, dim: int) -> np.ndarray:
    """
    Transformer-style sinusoidal position embedding, applied to diffusion
    timesteps instead of sequence positions. Deterministic, not learned.

    Args:
        timesteps: (batch,) integer array of timestep indices.
        dim: embedding dimension (must be even).

    Returns:
        (batch, dim) array.
    """
    half = dim // 2
    freqs = np.exp(-np.log(10000.0) * np.arange(half) / half)
    args = timesteps[:, None].astype(np.float64) * freqs[None, :]
    return np.concatenate([np.sin(args), np.cos(args)], axis=-1)


class DiffusionMLP:
    """
    Time-conditioned MLP that predicts the noise epsilon added to an image.

    Parameters are stored in a flat dict (self.params) so the generic Adam
    optimizer in nn.py can update all of them uniformly.
    """

    def __init__(self, data_dim=64, time_dim=32, hidden_dim=128, seed=0):
        rng = np.random.default_rng(seed)
        self.data_dim = data_dim
        self.time_dim = time_dim
        self.hidden_dim = hidden_dim

        # Main path.
        self.l1 = Dense(data_dim, hidden_dim, rng)
        self.relu1 = ReLU()
        self.l2 = Dense(hidden_dim, hidden_dim, rng)
        self.relu2 = ReLU()
        self.l3 = Dense(hidden_dim, data_dim, rng)  # output layer: linear, predicts noise

        # Time-embedding path (projects sinusoidal embedding -> hidden_dim,
        # then gets added elementwise into the main path's first hidden layer).
        self.t1 = Dense(time_dim, hidden_dim, rng)
        self.t_relu = ReLU()
        self.t2 = Dense(hidden_dim, hidden_dim, rng)

        self._layers = [self.l1, self.l2, self.l3, self.t1, self.t2]

    # -- parameter (de)serialization for the optimizer / checkpointing --

    def get_params(self):
        params = {}
        for i, layer in enumerate(self._layers):
            for name, val in layer.params().items():
                params[f"layer{i}_{name}"] = val
        return params

    def set_params(self, params):
        for i, layer in enumerate(self._layers):
            layer.set_params({
                "W": params[f"layer{i}_W"],
                "b": params[f"layer{i}_b"],
            })

    # -- forward / backward --

    def forward(self, x: np.ndarray, t_emb: np.ndarray):
        """
        Args:
            x: (batch, data_dim) noisy images x_t.
            t_emb: (batch, time_dim) sinusoidal timestep embeddings.

        Returns:
            predicted_noise: (batch, data_dim)
        """
        # Time-embedding branch.
        t_h1 = self.t1.forward(t_emb)
        t_h1_relu = self.t_relu.forward(t_h1)
        t_h2 = self.t2.forward(t_h1_relu)  # (batch, hidden_dim), added into main path

        # Main path.
        z1 = self.l1.forward(x)            # (batch, hidden_dim)
        h1_pre = z1 + t_h2                 # inject time conditioning
        h1 = self.relu1.forward(h1_pre)
        z2 = self.l2.forward(h1)
        h2 = self.relu2.forward(z2)
        out = self.l3.forward(h2)          # (batch, data_dim), predicted noise

        return out

    def backward(self, d_out: np.ndarray):
        """
        Backprop through every layer by hand, given dL/d(predicted_noise).

        Returns:
            grads: dict matching get_params() keys, ready for the optimizer.
        """
        grads = {}

        dh2, g_l3 = self.l3.backward(d_out)
        grads["layer2_W"], grads["layer2_b"] = g_l3["W"], g_l3["b"]

        dz2 = self.relu2.backward(dh2)
        dh1, g_l2 = self.l2.backward(dz2)
        grads["layer1_W"], grads["layer1_b"] = g_l2["W"], g_l2["b"]

        dh1_pre = self.relu1.backward(dh1)
        # h1_pre = z1 + t_h2, so gradient splits equally (addition rule) to
        # both the main path (z1) and the time-embedding path (t_h2).
        dz1 = dh1_pre
        dt_h2 = dh1_pre

        _, g_l1 = self.l1.backward(dz1)
        grads["layer0_W"], grads["layer0_b"] = g_l1["W"], g_l1["b"]

        dt_h1_relu, g_t2 = self.t2.backward(dt_h2)
        grads["layer4_W"], grads["layer4_b"] = g_t2["W"], g_t2["b"]

        dt_h1 = self.t_relu.backward(dt_h1_relu)
        _, g_t1 = self.t1.backward(dt_h1)
        grads["layer3_W"], grads["layer3_b"] = g_t1["W"], g_t1["b"]

        return grads
