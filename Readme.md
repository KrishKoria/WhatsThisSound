# WhatsThisSound - Audio Classification System

A comprehensive audio classification system that uses a Convolutional Neural Network (CNN) to classify sounds from the ESC-50 dataset. The project includes model training, inference API, and a web-based visualization frontend.

## Project Overview

This project implements an end-to-end audio classification pipeline that:

- Trains a ResNet-inspired CNN on the ESC-50 dataset (50 sound classes)
- Provides a Modal- hosted inference API for real-time predictions
- Features a Next.js frontend for audio upload and visualization
- Visualizes model feature maps and spectrograms for interpretability

## Architecture

### Backend Components

#### 1. Model Architecture (`model.py`)

- **AudioCNN**: ResNet-inspired architecture with residual blocks
- **ResidualBlock**: Custom implementation with feature map extraction
- Supports both inference and feature visualization modes
- 4 main layers with increasing channel depths (64→128→256→512)

#### 2. Training Pipeline (`train.py`)

- Uses ESC-50 dataset (Environmental Sound Classification)
- Implements data augmentation (MixUp, SpecAugment)
- Features label smoothing and OneCycleLR scheduling
- Trains on Modal cloud infrastructure with GPU support
- Includes TensorBoard logging for training monitoring

#### 3. Inference API (`main.py`)

- Modal-hosted FastAPI endpoint for real-time inference
- Processes WAV files uploaded as base64 strings
- Averages the ensemble listed in `serving.json` and returns top-3 predictions with confidence scores
- Extracts and returns feature maps for visualization
- Automatically resamples audio to 44.1kHz for consistency

### Frontend Components (`frontend/`)

#### 1. Main Application (`src/app/page.tsx`)

- File upload interface for WAV files
- Real-time prediction display with confidence scores
- Feature map visualization grid
- Waveform and spectrogram display

#### 2. Visualization Components

- **FeatureMap** (`src/components/FeatureMap.tsx`): Renders feature maps as heatmaps
- **Waveform** (`src/components/Waveform.tsx`): Audio waveform visualization
- **ColorScale** (`src/components/ColorScale.tsx`): Color legend for feature maps
- **Progress** (`src/components/ui/progress.tsx`): Confidence score bars

## Technical Details

### Audio Processing Pipeline

1.  **Input**: WAV files (any sample rate, mono/stereo)
2.  **Preprocessing**:
    - Convert to mono if stereo
    - Resample to 44.1kHz
    - Generate Mel spectrogram (128 mel bins, 1024 FFT)
    - Convert to dB scale
3.  **Model Input**: (1, 128, time_frames) tensor
4.  **Output**: 50-class probability distribution

### Model Training Features

- **Data Augmentation**:
  - MixUp (β=0.2) for improved generalization
  - SpecAugment (frequency/time masking)
- **Regularization**:
  - Label smoothing (0.1)
  - Dropout (0.5)
  - L2 weight decay (0.01)
- **Optimization**:
  - AdamW optimizer
  - OneCycleLR scheduler
  - 100 epochs; r1 picks the best epoch on fold 4, the final run trains a fixed 100 epochs

## Setup and Installation

### Prerequisites

- Python 3.10+ (for the Modal client; training and inference run on Python 3.12 in Modal)
- Node.js 20.9+ (required by Next.js 16)
- Modal account (for cloud deployment)
- pnpm (for frontend dependencies)

### Backend Setup

1.  **Install Python dependencies**:

    ```bash
    pip install -r requirements.txt
    ```

2.  **Configure Modal**:

    ```bash
    modal token new
    ```

3.  **Train the model**:

    ```bash
    modal run train.py
    ```

4.  **Deploy inference API**:
    ```bash
    modal deploy main.py
    ```

### Frontend Setup

1.  **Navigate to frontend directory**:

    ```bash
    cd frontend
    ```

2.  **Install dependencies**:

    ```bash
    pnpm install
    ```

3.  **Configure environment**:

    ```bash
    cp .env.example .env
    ```

    Update `NEXT_PUBLIC_INFERENCE_URL` with your Modal endpoint URL

4.  **Start development server**:
    ```bash
    pnpm dev
    ```

## Usage

### Training a New Model

```bash
modal run train.py                         # single run (r1 / r2 style)
modal run train.py::batch --jobs jobs.json # parallel experiments, final runs and scoring
```

`batch` reads a JSON list of jobs:

- `{"kind": "exp", "name": ..., "cfg": {...}}` trains on folds 1-3 and scores fold 4 only
- `{"kind": "final", "name": ..., "cfg": {...}}` trains on folds 1-4 for fixed epochs and saves `/models/final/<name>.pth`
- `{"kind": "score", "name": ..., "paths": [...], "fold": 5}` scores one model or an ensemble

Config keys: `width` (64), `crop_seconds` (0), `epochs` (100), `seed`, `swa_from` (0). The endpoint serves the models listed in `/models/serving.json` (`{"models": [paths], "crop_seconds": 0}`), or `best_model.pth` when that file is absent.

### Running Inference

```bash
modal run main.py
```

- Tests inference with a sample audio file
- Returns predictions and feature visualizations

### Using the Web Interface

1.  Start the frontend development server
2.  Navigate to `http:localhost:3000`
3.  Upload a WAV file using the file picker
4.  View predictions, feature maps, and spectrograms

## Dataset Information

### ESC-50 Dataset

- **Classes**: 50 sound categories
- **Samples**: 2000 audio clips (40 per class)
- **Duration**: 5 seconds per clip
- **Format**: 44.1kHz WAV files
- **Split**: folds 1-4 train, fold 5 is held out and scored once (see below)

### Sound Categories Include:

- Animals (dog, cat, bird, etc.)
- Natural sounds (rain, wind, fire)
- Human sounds (crying, laughing, coughing)
- Interior/domestic sounds (door, vacuum, clock)
- Exterior/urban sounds (car, siren, engine)

## Model Performance

Measured on ESC-50 fold 5, which never influences training or model choice:

| Run | Trained on | How the model was chosen | Top-1 | Top-3 |
| --- | --- | --- | --- | --- |
| r1 | folds 1-3 | best epoch on fold 4 | 73.0% | 86.75% |
| r2 | folds 1-4 | fixed 100 epochs, no epoch picking | 78.25% | 88.5% |
| **ensemble (deployed)** | folds 1-4 | 5 seeds, fixed 100 epochs, recipe chosen on fold 4 | **80.0%** | **91.25%** |

For reference: people score 81.3% on ESC-50 (Piczak, 2015), and the best published model trained from scratch scores 86.5% (as cited by Gong et al., 2021). Both average all five folds; these numbers are one fold.

### Recipe search

Every candidate change was trained on folds 1-3 and judged on fold 4, two seeds each, so fold 5 stayed untouched until the final score. Fold-4 top-1:

| Change | Fold 4 |
| --- | --- |
| Baseline, one model (mean of 5 seeds) | 81.9% |
| Train on random 2.5 s crops | 79.4% |
| Width 32 (5.3M parameters) | 79.9% |
| Stochastic weight averaging over the last epochs | no gain |
| 150 epochs instead of 100 | 82.1% (no gain) |
| Average of 2 seeds | 84.25% |
| Average of 5 seeds | 84.75% |

The locked recipe (width 64, full clips, 100 epochs, no SWA, 5 seeds) was then trained on folds 1-4 and scored once on fold 5. Seed 1 alone scores 78.5% there; the average of all five scores 80.0%.

- **Architecture**: ResNet-style CNN (3-4-6-3 residual blocks)
- **Parameters**: 21.3M trainable
- **Input**: normalised log-mel spectrogram of a 5-second window; longer clips are split into overlapping windows and averaged
- **Training**: mixup, SpecAugment and laptop-mic augmentation (gain, time shift, cheap-mic EQ, room noise)
- **Inference**: the five models' softmax outputs are averaged; the Modal endpoint answers lite requests in about 3s warm and full requests (with feature maps) in 7-8s, longer from cold
- **Guards** (lite mode): clips quieter than -50 dBFS return `quiet`; a top guess under 35% returns `unsure`

Earlier versions picked the best epoch on fold 5 and reported accuracy on the same fold, so their numbers were optimistic.

## API Reference

### Inference Endpoint

**POST** `/inference`

**Request Body**:

```json
{
  "data": "base64_encoded_wav_file"
}
```

**Response**:

```json
{
  "predictions": [
    {"class": "dog", "confidence": 0.85},
    {"class": "cat", "confidence": 0.12},
    {"class": "bird", "confidence": 0.03}
  ],
  "visualization": {
    "layer1": {"shape": [64, 32, 87], "values": [[...]]},
    "layer2": {"shape": [128, 16, 44], "values": [[...]]}
  },
  "input_spectrogram": {
    "shape": [128, 173],
    "values": [[...]]
  },
  "waveform": {
    "values": [...],
    "sample_rate": 44100,
    "duration": 5.0
  }
}
```

## File Structure

```
WhatsThisSound/
├── train.py              # Model training script
├── main.py               # Inference API server
├── model.py              # CNN model architecture
├── requirements.txt      # Python dependencies
├── Readme.md            # This file
└── frontend/            # Next.js web application
    ├── src/
    │   ├── app/
    │   │   ├── layout.tsx    # App layout
    │   │   └── page.tsx      # Main application page
    │   ├── components/
    │   │   ├── FeatureMap.tsx   # Feature map visualization
    │   │   ├── Waveform.tsx     # Audio waveform display
    │   │   ├── ColorScale.tsx   # Color scale legend
    │   │   └── ui/              # UI components
    │   ├── lib/
    │   │   ├── utils.ts         # Utility functions
    │   │   └── colors.ts        # Color mapping functions
    │   └── styles/
    │       └── globals.css      # Global styles
    ├── package.json
    └── next.config.js
```

## Technologies Used

### Backend

- **PyTorch**: Deep learning framework
- **torchaudio**: Audio processing
- **Modal**: Cloud infrastructure and deployment
- **FastAPI**: REST API framework
- **librosa**: Audio analysis
- **soundfile**: Audio I/O

### Frontend

- **Next.js 14**: React framework with App Router
- **TypeScript**: Type-safe JavaScript
- **Tailwind CSS**: Utility-first CSS framework
- **Radix UI**: Accessible UI components
- **T3 Stack**: Type-safe full-stack development
-
