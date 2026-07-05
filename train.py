#!/usr/bin/env python3
"""
Trains the from-scratch diffusion model.

By default, trains on scikit-learn's built-in digits dataset. To use your
own images instead:

    python train.py --data-dir path/to/your/images --image-size 16 16

Training objective (DDPM's simplified loss, L_simple):
    L = E_{x0, t, epsilon} [ || epsilon - eps_theta(x_t, t) ||^2 ]

i.e. sample a real image, a random timestep, add the corresponding amount
of noise, and train the network to predict exactly the noise that was
added. This is the entire DDPM training objective — no adversarial loss,
no VAE, just noise-prediction MSE.
"""

import argparse
import os

import numpy as np

from src.data import load_digit_data, load_images_from_folder
from src.diffusion import DiffusionSchedule, forward_diffusion_sample
from src.model import DiffusionMLP, sinusoidal_embedding
from src.nn import Adam


def train(x_data, num_epochs=800, batch_size=64, lr=2e-3, time_dim=32, hidden_dim=256,
          num_timesteps=200, seed=0, log_every=50):
    rng = np.random.default_rng(seed)

    n_samples, data_dim = x_data.shape

    schedule = DiffusionSchedule(num_timesteps=num_timesteps)
    model = DiffusionMLP(data_dim=data_dim, time_dim=time_dim, hidden_dim=hidden_dim, seed=seed)
    optimizer = Adam(model.get_params(), lr=lr)

    loss_history = []
    n_batches = max(1, n_samples // batch_size)

    for epoch in range(num_epochs):
        perm = rng.permutation(n_samples)
        epoch_losses = []

        for b in range(n_batches):
            idx = perm[b * batch_size: (b + 1) * batch_size]
            x0 = x_data[idx]

            t = rng.integers(0, num_timesteps, size=len(idx))
            x_t, noise = forward_diffusion_sample(x0, t, schedule, rng)
            t_emb = sinusoidal_embedding(t, time_dim)

            pred_noise = model.forward(x_t, t_emb)
            loss = np.mean((pred_noise - noise) ** 2)

            d_out = 2 * (pred_noise - noise) / (x0.shape[0] * data_dim)
            grads = model.backward(d_out)

            params = model.get_params()
            optimizer.step(params, grads)
            model.set_params(params)

            epoch_losses.append(loss)

        avg_loss = float(np.mean(epoch_losses))
        loss_history.append(avg_loss)

        if epoch % log_every == 0 or epoch == num_epochs - 1:
            print(f"epoch {epoch:4d}/{num_epochs}  loss = {avg_loss:.4f}")

    return model, schedule, loss_history


def main():
    parser = argparse.ArgumentParser(description="Train the tiny diffusion model.")
    parser.add_argument("--data-dir", default=None,
                        help="Folder of your own images. If omitted, uses sklearn digits.")
    parser.add_argument("--image-size", nargs=2, type=int, default=[16, 16],
                        metavar=("HEIGHT", "WIDTH"),
                        help="Resize custom images to this size (default: 16 16). "
                             "Keep small (<=32x32) since this is a plain MLP.")
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--hidden-dim", type=int, default=256)
    args = parser.parse_args()

    out_dir = os.path.join(os.path.dirname(__file__), "examples")
    os.makedirs(out_dir, exist_ok=True)

    if args.data_dir:
        x_data, image_shape = load_images_from_folder(args.data_dir, tuple(args.image_size))
        max_pixel_value = 255.0
    else:
        x_data, image_shape = load_digit_data()
        max_pixel_value = 16.0
        print(f"Loaded {x_data.shape[0]} images of shape {image_shape} "
              f"from sklearn digits, flattened to {x_data.shape[1]} dims")

    model, schedule, loss_history = train(
        x_data, num_epochs=args.epochs, hidden_dim=args.hidden_dim
    )

    # Save trained parameters + schedule config + data format so sample.py
    # can reload everything and reconstruct images correctly.
    params = model.get_params()
    np.savez(
        os.path.join(out_dir, "trained_model.npz"),
        **params,
        loss_history=np.array(loss_history),
        num_timesteps=schedule.T,
        image_height=image_shape[0],
        image_width=image_shape[1],
        max_pixel_value=max_pixel_value,
        hidden_dim=args.hidden_dim,
    )
    print(f"\nSaved trained model to {out_dir}/trained_model.npz")

    # Loss curve plot.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 4))
    plt.plot(loss_history)
    plt.xlabel("epoch")
    plt.ylabel("noise-prediction MSE loss")
    plt.title("Training loss (L_simple)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss_curve.png"), dpi=120)
    print(f"Saved loss curve to {out_dir}/loss_curve.png")


if __name__ == "__main__":
    main()
