# Tiny Diffusion Model — From Scratch (NumPy only, no PyTorch/JAX)

A DDPM-style diffusion model where *everything* is implemented from
scratch in raw NumPy: not just the diffusion math, but the neural network
itself — dense layers, ReLU, backpropagation, and the Adam optimizer, all
hand-derived, with no autograd engine underneath.

Trained on scikit-learn's built-in 8×8 digits dataset (1797 images, ships
with sklearn — no download required), since the goal here is understanding
every step of the pipeline, not chasing image fidelity.

## Why no PyTorch/JAX

This started as a deliberate constraint: implement the whole thing —
forward diffusion, the denoising network, backprop through that network,
and the reverse sampling process — without an autodiff framework. Every
`forward()` in [`src/nn.py`](src/nn.py) and [`src/model.py`](src/model.py)
has a matching, explicitly-coded `backward()`. That's more work than
`loss.backward()`, but it's the point: you can't fake understanding
backprop when you have to write the chain rule out by hand.
[`tests/test_nn_gradients.py`](tests/test_nn_gradients.py) verifies those
hand-written gradients against numerical finite-difference estimates
(max relative error ~1e-6 — see output below).

## Result

**Loss curve** (noise-prediction MSE over training):

![loss curve](examples/loss_curve.png)

**Denoising trajectory** — one sample, watched from pure noise (`x_T`) down
to the final generated image (`x_0`):

![denoising trajectory](examples/denoising_trajectory.png)

**Generated samples** (16 independent runs from pure noise):

![generated samples](examples/generated_samples.png)

**Honest take on quality**: these look like loops and strokes, not crisp
digits. That's expected, not a bug — a plain MLP has no notion of spatial
locality (no convolutions), and the dataset is tiny (1797 samples at 8×8
resolution). The point of this project is the from-scratch math and the
validated backprop, not FID scores. Swapping the MLP for a small CNN
(a natural extension — see below) would substantially improve fidelity.

## The math

### Forward process (adding noise)
DDPM's forward process is a fixed Markov chain that gradually adds Gaussian
noise. Its key property is a closed form that lets you jump straight to any
timestep `t` without simulating every intermediate step:

```
x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon,   epsilon ~ N(0, I)
```

where `alpha_t = 1 - beta_t` (`beta_t` is a small, increasing noise
schedule) and `alpha_bar_t = alpha_1 * alpha_2 * ... * alpha_t`. See
[`src/diffusion.py`](src/diffusion.py):`forward_diffusion_sample`.

### Training objective
Train a network `eps_theta(x_t, t)` to predict the exact noise that was
added, given the noisy image and the timestep:

```
L_simple = E[ || epsilon - eps_theta(x_t, t) ||^2 ]
```

This is the entirety of DDPM's simplified training objective (Ho et al.
2020) — one MSE loss, no adversarial or variational terms.

### Reverse process (generating)
Starting from pure noise `x_T ~ N(0, I)`, iteratively remove noise. This
implementation uses the "predict-x0-then-clip" parameterization, which
noticeably stabilizes sampling for small/undertrained models: at each step,
the noise prediction implies an estimate of the clean image, which gets
clipped to the valid `[-1, 1]` range before computing the next step's mean:

```
x0_pred   = (x_t - sqrt(1 - alpha_bar_t) * eps_theta(x_t, t)) / sqrt(alpha_bar_t)
x0_pred   = clip(x0_pred, -1, 1)

mean      = (sqrt(alpha_bar_{t-1}) * beta_t / (1 - alpha_bar_t)) * x0_pred
          + (sqrt(alpha_t) * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)) * x_t

x_{t-1}   = mean + sigma_t * z,     z ~ N(0, I) if t > 0 else 0
```

See [`src/diffusion.py`](src/diffusion.py):`reverse_diffusion_step`.

### The network
A small MLP, time-conditioned the way DDPM's U-Net is (inject a timestep
embedding into a hidden layer via addition):

```
x (64,) ---> Dense(64->256) ---+
                                 (+) --> ReLU --> Dense(256->256) --> ReLU --> Dense(256->64) --> predicted noise
t ---> sinusoidal_embed(32) --> Dense(32->256) --> ReLU --> Dense(256->256) --+
```

The timestep embedding uses the same sinusoidal encoding as Transformer
position embeddings, just applied to diffusion timesteps instead of
sequence positions. See [`src/model.py`](src/model.py).

### Backprop, done by hand
Every layer (`Dense`, `ReLU` in [`src/nn.py`](src/nn.py)) implements its own
forward and backward pass explicitly — e.g. `Dense.backward` computes
`dW = x^T @ d_out`, `db = sum(d_out)`, `dx = d_out @ W^T` directly from the
chain rule, with no computational graph tracking it automatically. The
`DiffusionMLP.backward` method in `src/model.py` then chains these together
by hand across the whole network, including correctly splitting gradient
flow at the point where the time-embedding branch is added into the main
path (an addition node passes its incoming gradient unchanged to both
branches).

**Validation**: [`tests/test_nn_gradients.py`](tests/test_nn_gradients.py)
perturbs each parameter by ±1e-5 and compares the resulting change in loss
against what `backward()` computed analytically. All parameters matched to
within ~1e-6 relative error:

```
[PASS] All parameter gradients match finite-difference estimates:
    layer0_W     max rel. error = 1.03e-06
    layer0_b     max rel. error = 1.82e-10
    layer1_W     max rel. error = 2.28e-10
    layer1_b     max rel. error = 3.27e-10
    layer2_W     max rel. error = 3.90e-09
    layer2_b     max rel. error = 8.05e-10
    layer3_W     max rel. error = 8.06e-11
    layer3_b     max rel. error = 1.77e-10
    layer4_W     max rel. error = 5.73e-09
    layer4_b     max rel. error = 5.34e-08
```

## Usage

```bash
pip install -r requirements.txt

# Validate the from-scratch backprop before trusting any training run
python tests/test_nn_gradients.py

# Train (takes ~1-2 minutes on CPU for 800 epochs on 1797 images)
python train.py

# Generate new images + visualize the denoising trajectory
python sample.py
```

Outputs land in `examples/`: `loss_curve.png`, `generated_samples.png`,
`denoising_trajectory.png`, and `trained_model.npz` (saved weights).

### Using your own images instead of the digits dataset

```bash
python train.py --data-dir path/to/your/images --image-size 16 16
python sample.py
```

`train.py` will load every `.jpg`/`.jpeg`/`.png`/`.bmp`/`.tiff` file in that
folder, convert to grayscale, resize to `--image-size`, and train on those
instead. `sample.py` needs no changes — it reads the image size, pixel
range, and hidden layer size back out of the saved checkpoint automatically.

**Keep `--image-size` small — 16×16 up to about 32×32.** This is a plain
MLP with no convolutional structure, so it has no notion of spatial
locality: larger or more detailed images will train slowly and produce
mostly blurry, unrecognizable results. For anything photographic, a small
CNN-based denoiser (noted under "Next steps" below) is a better fit — the
diffusion math and training loop in this repo would carry over unchanged,
only `src/model.py`'s architecture would need to change.

A practical starting point: 50-200 images of a fairly consistent, simple
subject (a single object category, consistent framing) at 16×16 or 20×20
grayscale, trained for 500-1000 epochs.

## Project structure

```
tiny-diffusion/
├── src/
│   ├── nn.py          # Dense, ReLU, Adam — hand-derived forward/backward
│   ├── model.py        # time-conditioned DiffusionMLP (forward + backward)
│   ├── diffusion.py     # forward noise process, reverse sampling, schedule
│   └── data.py          # loads sklearn digits, normalizes to [-1, 1]
├── tests/
│   └── test_nn_gradients.py   # finite-difference gradient check
├── train.py              # training loop, saves model + loss curve
├── sample.py              # reverse-process sampling, saves visualizations
├── examples/                # generated outputs (created by train/sample)
└── requirements.txt
```

## Natural next steps (not implemented here, by design — kept this weekend-scoped)

- Swap the MLP for a small CNN (convolutions would exploit the 2D spatial
  structure the current MLP has no notion of) — should meaningfully sharpen
  the generated digits.
- Classifier-free guidance to condition generation on a target digit label.
- DDIM sampling for faster generation (fewer reverse steps, deterministic).

## License

MIT
