# Accent Classifier

An end-to-end speech accent classification project built with PyTorch and Wav2Vec2. The project preprocesses raw speech recordings, fine-tunes a pretrained speech representation model, evaluates classification performance, and tests robustness under degraded audio conditions.

## Overview

This project classifies speaker accent/native-language labels from short speech recordings. It uses `facebook/wav2vec2-base` as the pretrained backbone and adds a linear classification head for the top accent classes in the dataset.

Key pieces:

- Audio preprocessing from MP3 to 16kHz mono WAV
- Stratified train/validation/test splitting
- Wav2Vec2 transfer learning with a custom classifier head
- Class-weighted loss for imbalanced labels
- Accuracy, macro-F1, and confusion-matrix evaluation
- Robustness testing with noise, reverb, and sample-rate degradation

## Project Structure

```text
accent-classifier/
├── src/
│   ├── dataset.py     # Audio preprocessing and DataLoaders
│   ├── model.py       # Wav2Vec2-based classifier
│   ├── train.py       # Training loop and checkpointing
│   ├── eval.py        # Test evaluation and confusion matrix
│   └── noise.py       # Audio degradation experiments
├── results/           # Generated evaluation plots and audio samples
├── notebooks/         # Exploratory analysis
├── requirements.txt
└── README.md
```

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Preprocess audio and verify the dataset pipeline:

```bash
python src/dataset.py
```

Train the model:

```bash
python src/train.py
```

Evaluate the best checkpoint:

```bash
python src/eval.py
```

Run robustness experiments:

```bash
python src/noise.py
```

## Results

The project generates:

- `results/confusion_matrix.png` for class-level evaluation
- `results/noise_experiment.png` for robustness under degraded audio
- Audio preview samples showing noise, reverb, and sample-rate transformations

## Notes

Raw audio data, processed audio files, and model checkpoints are intentionally excluded from version control because they are large. To reproduce the full training run, place the dataset under `data/raw/recordings/` with metadata in `data/raw/speakers_all.csv`.

## Tech Stack

Python, PyTorch, torchaudio, Hugging Face Transformers, Wav2Vec2, pandas, scikit-learn, matplotlib
