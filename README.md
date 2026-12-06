# Tiny Video Generator from Scratch

A compact, CPU-friendly video prediction demo built with **pure PyTorch** and Pillow. It learns from moving geometric spots generated on the fly: no downloads, datasets, pretrained weights, `torchvision`, or GPU required. New model weights begin randomized on every training run (the seed makes a run reproducible).

## What it does

The training script creates batches of short grayscale clips with a bright square spot bouncing inside a small frame. A tiny convolutional recurrent network encodes each frame, updates a spatial hidden state, and decodes a prediction for the next frame. Training uses mean squared error and Adam. The generator feeds each prediction back in to make a GIF.

This is an educational toy model: its motion is learned from synthetic examples and long rollouts can blur or drift. It is not a general-purpose text-to-video system.

## Requirements

- Windows 10/11, Python 3.11, and a few hundred MB of free RAM
- CPU only; no external data or model downloads

## Setup (PowerShell)

```powershell
cd video_generator_from_scratch
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again. Alternatively run `.venv\Scripts\python.exe` directly.

## Train

```powershell
python train_video.py
```

The defaults train 20 epochs with batches of 8, clips of 8 frames, 16×16 pixels, and 20 batches per epoch. The script prints the mean training MSE and saves `video_model.pth` in the current directory.

Customize the run:

```powershell
python train_video.py --epochs 30 --batch-size 8 --seq-len 8 --frame-size 16 --steps-per-epoch 20 --lr 0.001 --seed 7
```

For a quick first run, try `--epochs 2 --steps-per-epoch 3`. Larger frames, batches, and step counts take longer. The dataset is generated directly on CPU and is never stored as a separate dataset.

## Generate a GIF

```powershell
python generate_video.py --model video_model.pth --output generated_video.gif --frames 24 --scale 12
```

The tiny grayscale frames are enlarged with nearest-neighbor scaling for crisp pixel art. `--seed` sets the starting spot. The output GIF is 150 ms per frame and loops continuously.

## Project files

- `train_video.py` — synthetic data generator, recurrent CNN, training loop, and checkpoint save
- `generate_video.py` — autoregressive rollout and Pillow GIF export
- `requirements.txt` — PyTorch and Pillow

## Troubleshooting

- **`No module named torch` / `PIL`:** activate the project environment and run `pip install -r requirements.txt`.
- **Checkpoint not found:** train first, or pass the correct path with `--model`.
- **Training is slow:** lower `--epochs`, `--steps-per-epoch`, or `--batch-size`; close other CPU-heavy apps.
- **PowerShell activation is blocked:** use the process-scoped command above or invoke `.venv\Scripts\python.exe` directly.

## Performance notes

This small convolutional model and tiny generated tensors are designed to fit comfortably on an ordinary 8 GB CPU laptop. Runtime depends on CPU and chosen settings; the defaults are intentionally modest, but training may take a few minutes on slower machines. No GPU is used and no large files are downloaded. The checkpoint and generated GIF are ignored by Git by default.
