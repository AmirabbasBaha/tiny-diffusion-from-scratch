#!/usr/bin/env python3
"""
Generates new images by running the reverse diffusion process: start from
pure Gaussian noise x_T, and iteratively denoise down to x_0 using the
trained model's noise predictions.

Also saves a visualization of the denoising trajectory (x_T -> x_0) for a
single sample, so you can see the image emerge from noise step by step —
this is the picture that makes diffusion models click intuitively.

Automatically reads image size / pixel range / hidden_dim from the
checkpoint saved by train.py, so this works for both the default digits
dataset and any custom image folder you trained on.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import unnormalize
from src.diffusion import DiffusionSchedule, reverse_diffusion_step
from src.model import DiffusionMLP, sinusoidal_embedding


def load_trained_model(path, time_dim=32):
    npz = np.load(path)
    metadata_keys = {
        "loss_history", "num_timesteps", "image_height", "image_width",
        "max_pixel_value", "hidden_dim",
    }

    image_h = int(npz["image_height"]) if "image_height" in npz.files else 8
    image_w = int(npz["image_width"]) if "image_width" in npz.files else 8
    max_pixel_value = float(npz["max_pixel_value"]) if "max_pixel_value" in npz.files else 16.0
    hidden_dim = int(npz["hidden_dim"]) if "hidden_dim" in npz.files else 256
    data_dim = image_h * image_w

    model = DiffusionMLP(data_dim=data_dim, time_dim=time_dim, hidden_dim=hidden_dim)
    params = {k: npz[k] for k in npz.files if k not in metadata_keys}
    model.set_params(params)
    num_timesteps = int(npz["num_timesteps"])

    return model, num_timesteps, (image_h, image_w), max_pixel_value


def sample(model, schedule, num_samples, data_dim, time_dim, rng, save_trajectory_for=0):
    """
    Run the full reverse process. If save_trajectory_for is set to a sample
    index (0-indexed), also returns the list of intermediate images for
    that one sample (for visualization).
    """
    x = rng.standard_normal((num_samples, data_dim))
    trajectory = [x[save_trajectory_for].copy()]

    for t in reversed(range(schedule.T)):
        t_batch = np.full(num_samples, t)
        t_emb = sinusoidal_embedding(t_batch, time_dim)
        predicted_noise = model.forward(x, t_emb)
        x = reverse_diffusion_step(x, t, predicted_noise, schedule, rng)

        if t % 20 == 0 or t == 0:
            trajectory.append(x[save_trajectory_for].copy())

    return x, trajectory


def main():
    parser = argparse.ArgumentParser(description="Generate images from a trained diffusion model.")
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    base_dir = os.path.dirname(__file__)
    model_path = os.path.join(base_dir, "examples", "trained_model.npz")
    out_dir = os.path.join(base_dir, "examples")

    time_dim = 32
    model, num_timesteps, image_shape, max_pixel_value = load_trained_model(model_path, time_dim)
    data_dim = image_shape[0] * image_shape[1]
    schedule = DiffusionSchedule(num_timesteps=num_timesteps)

    rng = np.random.default_rng(args.seed)
    num_samples = args.num_samples
    generated, trajectory = sample(model, schedule, num_samples, data_dim, time_dim, rng,
                                    save_trajectory_for=0)

    # --- Grid of generated samples ---
    images = unnormalize(generated, max_pixel_value).reshape(num_samples, *image_shape)
    grid_cols = int(np.ceil(np.sqrt(num_samples)))
    grid_rows = int(np.ceil(num_samples / grid_cols))
    fig, axes = plt.subplots(grid_rows, grid_cols, figsize=(1.5 * grid_cols, 1.5 * grid_rows))
    axes_flat = np.array(axes).reshape(-1)
    for i, ax in enumerate(axes_flat):
        if i < num_samples:
            ax.imshow(images[i], cmap="gray_r", vmin=0, vmax=max_pixel_value)
        ax.axis("off")
    fig.suptitle("Generated samples (pure noise -> reverse diffusion)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "generated_samples.png"), dpi=120)
    print(f"Saved generated sample grid to {out_dir}/generated_samples.png")

    # --- Denoising trajectory for one sample ---
    traj_images = [unnormalize(img, max_pixel_value).reshape(*image_shape) for img in trajectory]
    n_frames = len(traj_images)
    fig, axes = plt.subplots(1, n_frames, figsize=(1.3 * n_frames, 1.5))
    for i, (ax, img) in enumerate(zip(axes, traj_images)):
        ax.imshow(img, cmap="gray_r", vmin=0, vmax=max_pixel_value)
        ax.axis("off")
    fig.suptitle("Denoising trajectory: x_T (noise) -> x_0 (generated image)", y=1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "denoising_trajectory.png"), dpi=120, bbox_inches="tight")
    print(f"Saved denoising trajectory to {out_dir}/denoising_trajectory.png")


if __name__ == "__main__":
    main()
