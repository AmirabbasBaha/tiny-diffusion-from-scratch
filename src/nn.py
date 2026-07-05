"""
A minimal neural network implemented in raw NumPy — no autograd, no
PyTorch/JAX. Every forward pass has a matching, hand-derived backward pass.

This is deliberately NOT a generic autodiff engine (no computation graph,
no .backward() magic). Each layer explicitly implements the chain rule for
its own operation. This is more work than using a framework, but it's the
whole point of the project: understanding exactly what backprop computes,
not just calling it.

Layers implemented:
  - Dense (fully connected, y = xW + b)
  - ReLU
  - a small Adam optimizer that works over a flat dict of parameters

Gradient correctness is checked numerically in tests/test_nn_gradients.py.
"""

import numpy as np


def he_init(fan_in, fan_out, rng):
    """He initialization — good default for ReLU networks."""
    std = np.sqrt(2.0 / fan_in)
    return rng.normal(0, std, size=(fan_in, fan_out))


class Dense:
    """Fully connected layer: y = x @ W + b.

    Forward:  y = xW + b
    Backward (given dL/dy):
        dL/dW = x^T @ dL/dy
        dL/db = sum over batch of dL/dy
        dL/dx = dL/dy @ W^T
    """

    def __init__(self, in_dim, out_dim, rng):
        self.W = he_init(in_dim, out_dim, rng)
        self.b = np.zeros(out_dim)
        self._x = None  # cached input for backward

    def forward(self, x):
        self._x = x
        return x @ self.W + self.b

    def backward(self, d_out):
        dW = self._x.T @ d_out
        db = d_out.sum(axis=0)
        dx = d_out @ self.W.T
        return dx, {"W": dW, "b": db}

    def params(self):
        return {"W": self.W, "b": self.b}

    def set_params(self, params):
        self.W = params["W"]
        self.b = params["b"]


class ReLU:
    """ReLU: y = max(0, x). Gradient passes through only where x > 0."""

    def __init__(self):
        self._mask = None

    def forward(self, x):
        self._mask = (x > 0).astype(x.dtype)
        return x * self._mask

    def backward(self, d_out):
        return d_out * self._mask


class Adam:
    """
    Adam optimizer over a flat dict of {name: array} parameters and
    matching {name: array} gradients.

    Standard Adam update:
        m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
        v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
        m_hat = m_t / (1 - beta1^t)
        v_hat = v_t / (1 - beta2^t)
        theta -= lr * m_hat / (sqrt(v_hat) + eps)
    """

    def __init__(self, param_shapes: dict, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in param_shapes.items()}
        self.v = {k: np.zeros_like(v) for k, v in param_shapes.items()}

    def step(self, params: dict, grads: dict):
        self.t += 1
        for k in params:
            g = grads[k]
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * (g ** 2)
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
