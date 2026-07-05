"""
Numerical gradient check for the from-scratch backward pass.

When you write backprop by hand, the single most important thing to verify
is that your analytic gradients actually match the true gradient of the
loss. We do this the standard way: perturb each parameter by a tiny epsilon,
measure how much the loss changes, and compare that numerical estimate to
what backward() computed analytically.

    numerical_grad ~= (Loss(theta + eps) - Loss(theta - eps)) / (2 * eps)

If these disagree by more than ~1e-4 relative error, the backward pass has
a bug.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.model import DiffusionMLP, sinusoidal_embedding


def numerical_gradient(loss_fn, param, eps=1e-5):
    """Central finite-difference gradient for every entry of `param`."""
    grad = np.zeros_like(param)
    it = np.nditer(param, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = param[idx]

        param[idx] = orig + eps
        loss_plus = loss_fn()

        param[idx] = orig - eps
        loss_minus = loss_fn()

        param[idx] = orig
        grad[idx] = (loss_plus - loss_minus) / (2 * eps)
        it.iternext()
    return grad


def test_gradients_match_numerical():
    rng = np.random.default_rng(0)
    batch_size, data_dim, time_dim = 4, 64, 32

    model = DiffusionMLP(data_dim=data_dim, time_dim=time_dim, hidden_dim=16, seed=1)
    x = rng.normal(size=(batch_size, data_dim))
    t = rng.integers(0, 200, size=batch_size)
    t_emb = sinusoidal_embedding(t, time_dim)
    target_noise = rng.normal(size=(batch_size, data_dim))

    def compute_loss():
        pred = model.forward(x, t_emb)
        return np.mean((pred - target_noise) ** 2)

    # Analytic gradient via our hand-written backward pass.
    pred = model.forward(x, t_emb)
    d_out = 2 * (pred - target_noise) / (batch_size * data_dim)
    analytic_grads = model.backward(d_out)

    # Check a representative subset of parameters (checking every single
    # weight would be slow; a few per layer is enough to catch bugs).
    params_to_check = model.get_params()
    max_rel_errors = {}

    for name, param in params_to_check.items():
        # Sample a handful of random indices from this parameter tensor.
        flat_size = param.size
        n_check = min(5, flat_size)
        flat_indices = rng.choice(flat_size, size=n_check, replace=False)

        analytic_flat = analytic_grads[name].flatten()
        errors = []
        for flat_idx in flat_indices:
            multi_idx = np.unravel_index(flat_idx, param.shape)
            orig = param[multi_idx]

            param[multi_idx] = orig + 1e-5
            loss_plus = compute_loss()
            param[multi_idx] = orig - 1e-5
            loss_minus = compute_loss()
            param[multi_idx] = orig

            numerical = (loss_plus - loss_minus) / (2 * 1e-5)
            analytic = analytic_flat[flat_idx]
            rel_error = abs(numerical - analytic) / (abs(numerical) + abs(analytic) + 1e-8)
            errors.append(rel_error)

        max_rel_errors[name] = max(errors)

    worst_param = max(max_rel_errors, key=max_rel_errors.get)
    worst_error = max_rel_errors[worst_param]

    assert worst_error < 1e-4, (
        f"Gradient mismatch in {worst_param}: relative error {worst_error:.2e}"
    )

    print("[PASS] All parameter gradients match finite-difference estimates:")
    for name, err in sorted(max_rel_errors.items()):
        print(f"    {name:12s} max rel. error = {err:.2e}")


if __name__ == "__main__":
    test_gradients_match_numerical()
