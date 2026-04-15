# shape-lab

[简体中文](./README_CN.md) | [English](./README.md)

`shape-lab` is a lightweight experimental project written in Rust: it first generates image datasets of circles, rectangles, and triangles, then trains a handwritten CNN, and visualizes the data and training process using Rerun. **Inspired** by [Neural Network in C that Recognizes Shapes](https://youtu.be/fST6s4aOxuE?si=bMtj9YeX4khFOdw-)

## Project Structure

```text
src/
├── app.rs        # Training pipeline, data generation, inference demo
├── cnn.rs        # Handwritten CNN and training steps
├── lib.rs        # Module exports
├── main.rs       # CLI entry point
└── canvas/       # Canvas, colors, sampling, and shape definitions
```

## Features

* Randomly generates `28x28` geometric shape datasets
* Trains a small convolutional neural network using `burn` + `wgpu`
* Logs datasets, training metrics, and inference results to Rerun
* Supports command-line parameters to adjust sample size, training epochs, learning rate, and more

## Usage

After installing dependencies, simply run:

```bash
cargo run --
```

By default, this executes the full pipeline: dataset generation, model training, and inference demo.

### Common Commands

```bash
# Only generate dataset and save as shape_dataset.rrd
cargo run -- dataset

# Generate dataset and train the model
cargo run -- train --epochs 500 --samples-per-shape 300

# Run full pipeline but do not attempt to connect to Rerun Viewer
cargo run -- run --no-viewer
```

### Common Parameters

```bash
--width 28
--height 28
--samples-per-shape 200
--epochs 2000
--learning-rate 0.005
--train-ratio 0.8
--inference-samples 12
--dataset-rrd shape_dataset.rrd
```

You can view the full help with:

```bash
cargo run -- --help
```

## Development

```bash
cargo fmt
cargo check
```

If a Rerun Viewer is already running locally, the program will connect to it preferentially; otherwise, it will fall back to in-memory buffering while continuing to output `.rrd` files.
