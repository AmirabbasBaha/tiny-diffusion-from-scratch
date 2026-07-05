"""
DDPM forward and reverse process math (Ho et al., 2020), implemented
directly from the closed-form equations.

Forward process (adding noise):
    q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
  which lets us jump straight to any timestep t without simulating every
  intermediate step:
    x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon,  epsilon ~ N(0, I)

Reverse process (removing noise, one step at a time):
    x_{t-1} = 1/sqrt(alpha_t) * (x_t - (beta_t / sqrt(1 - alpha_bar_t)) * eps_theta(x_t, t))
              + sigma_t * z,     z ~ N(0, I) if t > 0 else 0

where alpha_t = 1 - beta_t, alpha_bar_t = product of alpha_1..alpha_t, and
eps_theta is the neural network's noise prediction.
"""

import numpy as np


class DiffusionSchedule:
    def __init__(self, num_timesteps=200, beta_start=1e-4, beta_end=0.02):
        self.T = num_timesteps
        self.betas = np.linspace(beta_start, beta_end, num_timesteps)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = np.cumprod(self.alphas)
        # alpha_bar_{t-1}, with alpha_bar_{-1} defined as 1.0
        self.alpha_bars_prev = np.concatenate([[1.0], self.alpha_bars[:-1]])
        # Posterior variance for sampling (see DDPM eq. 7):
        #   sigma_t^2 = beta_t * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)
        self.posterior_variance = (
            self.betas * (1.0 - self.alpha_bars_prev) / (1.0 - self.alpha_bars)
        )


def forward_diffusion_sample(x0: np.ndarray, t: np.ndarray, schedule: DiffusionSchedule,
                              rng: np.random.Generator):
    """
    Sample x_t ~ q(x_t | x_0) directly using the closed-form equation, and
    return the exact noise used (this is the training target).

    Args:
        x0: (batch, data_dim) clean images.
        t: (batch,) integer timesteps, one per example.
        schedule: DiffusionSchedule instance.
        rng: numpy Generator.

    Returns:
        (x_t, noise) both (batch, data_dim).
    """
    noise = rng.standard_normal(x0.shape)
    sqrt_ab = np.sqrt(schedule.alpha_bars[t])[:, None]
    sqrt_1mab = np.sqrt(1.0 - schedule.alpha_bars[t])[:, None]
    x_t = sqrt_ab * x0 + sqrt_1mab * noise
    return x_t, noise


def reverse_diffusion_step(x_t: np.ndarray, t: int, predicted_noise: np.ndarray,
                            schedule: DiffusionSchedule, rng: np.random.Generator,
                            clip_x0: bool = True):
    """
    Perform one reverse-process step: x_t -> x_{t-1}, given the network's
    noise prediction at this timestep.

    Uses the "predict x0, then clip" parameterization (DDPM appendix): the
    noise prediction implies an estimate of the original clean image x0;
    clipping that estimate to the valid data range ([-1, 1]) before
    computing the posterior mean is a standard trick that meaningfully
    stabilizes sampling for small/undertrained models, since it prevents
    early noisy predictions from compounding into out-of-range values.

        x0_pred = (x_t - sqrt(1 - alpha_bar_t) * eps_theta) / sqrt(alpha_bar_t)
        x0_pred = clip(x0_pred, -1, 1)                      [if clip_x0]

        posterior mean = (sqrt(alpha_bar_{t-1}) * beta_t / (1 - alpha_bar_t)) * x0_pred
                        + (sqrt(alpha_t) * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)) * x_t
    """
    alpha_t = schedule.alphas[t]
    alpha_bar_t = schedule.alpha_bars[t]
    alpha_bar_prev = schedule.alpha_bars_prev[t]
    beta_t = schedule.betas[t]

    x0_pred = (x_t - np.sqrt(1.0 - alpha_bar_t) * predicted_noise) / np.sqrt(alpha_bar_t)
    if clip_x0:
        x0_pred = np.clip(x0_pred, -1.0, 1.0)

    coef_x0 = (np.sqrt(alpha_bar_prev) * beta_t) / (1.0 - alpha_bar_t)
    coef_xt = (np.sqrt(alpha_t) * (1.0 - alpha_bar_prev)) / (1.0 - alpha_bar_t)
    mean = coef_x0 * x0_pred + coef_xt * x_t

    if t > 0:
        sigma_t = np.sqrt(schedule.posterior_variance[t])
        z = rng.standard_normal(x_t.shape)
        return mean + sigma_t * z
    return mean
