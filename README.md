# Emotion-Conditioned Tacotron2 Text-to-Speech System

## Overview

This repository contains a complete implementation of an emotion-conditioned Tacotron2 text-to-speech (TTS) system. The system generates mel-spectrograms from text input conditioned on emotion labels, enabling expressive speech synthesis with controllable emotional prosody.

## Architecture

The system implements a two-stage TTS pipeline:

1. **Acoustic Model (Tacotron2)**: Converts text and emotion labels into mel-spectrograms
2. **Vocoder (HiFi-GAN)**: Converts mel-spectrograms into audio waveforms (implementation by Team B)

### Key Features

- Emotion conditioning through learnable emotion embeddings
- Location-sensitive attention mechanism
- Autoregressive decoder with post-processing network
- Support for multiple emotions: neutral, amused, angry, disgusted, sleepy
- Mixed precision training for efficient GPU utilization
- Comprehensive evaluation metrics

## Project Structure

```
TTS/
├── modules/                 # Core model implementation
│   ├── data_loader.py      # Dataset loading and preprocessing
│   ├── emotion_encoder.py  # Encoder with emotion conditioning
│   ├── attention.py        # Location-sensitive attention mechanism
│   ├── decoder.py          # Autoregressive decoder and postnet
│   ├── tacotron2.py        # Full model integration
│   └── utils.py            # Audio processing utilities
├── notebooks/              # Jupyter notebooks for Colab
│   ├── 01_prepare_data.ipynb      # Dataset exploration
│   ├── 02_train_tacotron2.ipynb   # Model training
│   ├── 03_evaluate.ipynb          # Model evaluation
│   └── 04_inference.ipynb         # Audio generation
├── configs/
│   └── config.yaml         # Hyperparameters and configuration
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for training)
- 16GB+ RAM (for dataset loading)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd TTS
```

2. Create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset Preparation

### Required Datasets

1. **LJSpeech Dataset**
   - Source: https://keithito.com/LJ-Speech-Dataset/
   - Size: ~2.6 GB
   - Contains: 13,100 audio clips (24 hours) at 22.05 kHz
   - All samples labeled as neutral emotion

2. **EmoV-DB Dataset**
   - Source: https://www.openslr.org/115/
   - Size: ~1.5 GB
   - Contains: 5,000+ utterances across 4 speakers and 5 emotions
   - Emotions: neutral, amused, angry, disgusted, sleepy

### Dataset Storage

**For Google Colab Usage:**

Datasets are stored in Google Drive. The notebooks are pre-configured to access datasets from Google Drive after mounting. Upload datasets to your Google Drive project folder and update the paths in the notebooks accordingly. No local dataset storage is required when using Colab.

**For Local Development:**

Place datasets in the following local structure:

```
data/
├── LJSpeech-1.1/
│   ├── metadata.csv
│   └── wavs/
│       └── *.wav
└── EmoV-DB/
    ├── bea/
    │   ├── Amused/
    │   ├── Angry/
    │   ├── Disgusted/
    │   ├── Neutral/
    │   └── Sleepy/
    ├── jenie/
    ├── josh/
    └── sam/
```

## Configuration

Edit `configs/config.yaml` to configure hyperparameters:

- Model architecture parameters (embedding dimensions, hidden sizes)
- Audio processing settings (sampling rate, mel bins, hop length)
- Training parameters (learning rate, batch size, checkpoint interval)
- Dataset paths

## Usage

### Google Colab Setup

The notebooks are configured for Google Colab with Google Drive integration:

1. Upload project folder to Google Drive
   - Upload `modules/`, `notebooks/`, and `configs/` folders
2. Upload datasets to Google Drive
   - Upload `LJSpeech-1.1/` and `EmoV-DB/` folders
   - Datasets are stored in Google Drive, not in the repository
3. Open notebooks in Colab
4. Update dataset paths in the notebooks to match your Google Drive folder structure
5. Mount Google Drive when prompted (first cell in each notebook)
6. Run cells sequentially

**Note:** All datasets, checkpoints, and outputs are stored in Google Drive. The repository does not contain dataset files due to size constraints.

### Local Development

For local development, update paths in `configs/config.yaml`:

```yaml
ljspeech_root: "data/LJSpeech-1.1"
emovdb_root: "data/EmoV-DB"
```

### Training

Execute the training notebook (`02_train_tacotron2.ipynb`) or use the modules directly:

```python
from modules.data_loader import TTSDataset, collate_fn
from modules.tacotron2 import Tacotron2
from torch.utils.data import DataLoader
import torch

# Load dataset
dataset = TTSDataset(
    ljspeech_root="data/LJSpeech-1.1",
    emovdb_root="data/EmoV-DB"
)

# Create model
model = Tacotron2().to(device)

# Training loop (see notebook for complete implementation)
```

### Inference

Generate mel-spectrograms from text and emotion:

```python
from modules.tacotron2 import Tacotron2
import torch

model = Tacotron2()
model.load_state_dict(torch.load('checkpoints/latest.pth'))
model.eval()

# Generate mel-spectrogram
text = "Hello, this is a test."
emotion = 0  # neutral
mel, alignment = model.generate(text, emotion)
```

## Model Architecture

### Encoder

- Character embeddings (256 symbols → 512 dimensions)
- Three convolutional layers with batch normalization
- Bidirectional LSTM (256 hidden units → 512 output)
- Emotion embedding layer (5 emotions → 512 dimensions)
- Emotion conditioning via addition to encoder outputs

### Attention

- Location-sensitive attention mechanism
- Location convolution (kernel size 31)
- Query-key-value attention with location features
- Softmax normalization for attention weights

### Decoder

- Prenet: Two fully connected layers with dropout (0.5)
- Attention RNN: Single-layer LSTM (1024 hidden units)
- Decoder RNN: Single-layer LSTM (1024 hidden units)
- Mel projection: Linear layer to 80 mel bins
- Stop token prediction: Binary classification head
- Postnet: Five convolutional layers for refinement

## Training

### Hyperparameters

- Learning rate: 1e-3
- Batch size: 16
- Optimizer: Adam
- Mixed precision: FP16 (when GPU available)
- Checkpoint interval: Every 1000 steps

### Loss Functions

- Mel-spectrogram loss: Mean Squared Error (MSE)
- Stop token loss: Binary Cross-Entropy with Logits (BCE)

### Monitoring

- TensorBoard logging for loss visualization
- Attention alignment plots every 500 steps
- Checkpoint saving for model persistence

## Evaluation Metrics

- **MCD (Mel Cepstral Distortion)**: Objective acoustic quality metric
- **Attention Alignment**: Visual inspection of attention weights
- **MOS Prediction**: Optional subjective quality assessment
- **WER (Word Error Rate)**: Optional intelligibility assessment using ASR

## Emotion Mapping

| Emotion | ID | Description |
|---------|----|----|
| neutral | 0 | Baseline neutral speech |
| amused | 1 | Happy, cheerful prosody |
| angry | 2 | Aggressive, high-energy prosody |
| disgusted | 3 | Contemptuous, negative prosody |
| sleepy | 4 | Low-energy, drowsy prosody |

## Dependencies

Key dependencies include:

- PyTorch 2.0+
- torchaudio 2.0+
- librosa (audio processing)
- numpy, pandas (data processing)
- matplotlib, tensorboard (visualization)
- pyyaml (configuration)

See `requirements.txt` for complete list.

## Performance Considerations

- GPU memory: ~8-12 GB VRAM recommended for batch size 16
- Training time: ~24-48 hours on NVIDIA T4 GPU for convergence
- Inference speed: Real-time factor ~0.1x (10x faster than real-time)

## Limitations

- Requires GPU for efficient training
- Large dataset storage requirements (~4 GB)
- Training time scales with dataset size
- Emotion conditioning effectiveness depends on training data quality

## Future Work

- Integration with HiFi-GAN vocoder for end-to-end audio generation
- Fine-tuning on domain-specific datasets
- Multi-speaker emotion conditioning
- Real-time inference optimization

## License

This project is for educational and research purposes.

## Citation

If you use this code, please cite the relevant papers:

- Tacotron2: Shen et al., "Natural TTS synthesis by conditioning WaveNet on mel spectrogram predictions." arXiv:1712.05884
- EmoV-DB: Adigwe et al., "The emotional voices database: Towards controlling the emotion dimension in voice generation systems." arXiv:1806.09514

## Contact

For questions or issues, please open an issue in the repository.

## Acknowledgments

- LJSpeech dataset by Keith Ito
- EmoV-DB dataset by NUMEDIART
- Tacotron2 architecture by Google DeepMind
