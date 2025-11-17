# Punjabi Mobile TTS Pipeline

A complete pipeline for training and deploying Punjabi Text-to-Speech models optimized for mobile devices (Android/iOS).

## Overview

This project implements a production-ready TTS pipeline using:
- **Acoustic Model:** FastSpeech 2 (lightweight variant)
- **Vocoder:** Multi-band MelGAN
- **Target Platforms:** Android (TFLite), iOS (CoreML)
- **Model Size:** <20MB (quantized)
- **Language:** Punjabi (Gurmukhi script)

## Directory Structure

```
punjabi_tts_pipeline/
├── data/                       # Dataset storage
│   ├── raw/                    # Raw audio files from recording/download
│   ├── processed/              # Processed audio (22050Hz, mono, 16-bit)
│   ├── metadata/               # Text transcriptions and metadata
│   └── alignments/             # Forced alignment outputs (MFA)
│
├── configs/                    # Configuration files
│   ├── fastspeech2.yaml        # Acoustic model config
│   ├── vocoder.yaml            # Vocoder config
│   └── preprocessing.yaml      # Data preprocessing config
│
├── scripts/                    # Python scripts
│   ├── preprocessing/          # Data preparation
│   │   ├── audio_process.py    # Audio normalization and processing
│   │   ├── text_normalize.py   # Punjabi text normalization
│   │   └── forced_align.py     # Forced alignment using MFA
│   ├── training/               # Model training
│   │   ├── train_acoustic.py   # Train FastSpeech 2
│   │   └── train_vocoder.py    # Train Multi-band MelGAN
│   ├── conversion/             # Model format conversion
│   │   ├── to_onnx.py          # PyTorch → ONNX
│   │   ├── to_tflite.py        # ONNX → TFLite
│   │   └── to_coreml.py        # ONNX → CoreML
│   └── evaluation/             # Evaluation scripts
│       ├── objective_eval.py   # MCD, F0 RMSE, RTF
│       └── subjective_eval.py  # MOS test utilities
│
├── models/                     # Trained models
│   ├── checkpoints/            # Training checkpoints
│   ├── onnx/                   # ONNX models
│   ├── tflite/                 # TensorFlow Lite models
│   └── coreml/                 # CoreML models
│
├── mobile/                     # Mobile integration code
│   ├── android/                # Android (Kotlin) example
│   └── ios/                    # iOS (Swift) example
│
├── tests/                      # Test data and scripts
│   ├── test_samples/           # Test text samples
│   └── test_audio/             # Generated test audio
│
├── docs/                       # Documentation
│   ├── API.md                  # API documentation
│   ├── TRAINING.md             # Training guide
│   └── DEPLOYMENT.md           # Deployment guide
│
├── requirements.txt            # Python dependencies
├── environment.yml             # Conda environment
└── MOBILE_TTS_PIPELINE_PLAN.md # Complete project plan
```

## Quick Start

### 1. Environment Setup

```bash
# Create conda environment
conda env create -f environment.yml
conda activate punjabi_tts

# Or use pip
pip install -r requirements.txt
```

### 2. Data Preparation

```bash
# Place your audio files in data/raw/
# Create metadata file: data/metadata/metadata.csv

# Process audio files
python scripts/preprocessing/audio_process.py \
    --input data/raw \
    --output data/processed

# Normalize Punjabi text
python scripts/preprocessing/text_normalize.py \
    --input data/metadata/metadata.csv \
    --output data/metadata/normalized.csv

# Run forced alignment
python scripts/preprocessing/forced_align.py \
    --audio data/processed \
    --metadata data/metadata/normalized.csv \
    --output data/alignments
```

### 3. Training

```bash
# Train acoustic model (FastSpeech 2)
python scripts/training/train_acoustic.py \
    --config configs/fastspeech2.yaml \
    --output models/checkpoints/fastspeech2

# Train vocoder (Multi-band MelGAN)
python scripts/training/train_vocoder.py \
    --config configs/vocoder.yaml \
    --output models/checkpoints/vocoder
```

### 4. Model Conversion

```bash
# Convert to ONNX
python scripts/conversion/to_onnx.py \
    --checkpoint models/checkpoints/fastspeech2/best_model.pth \
    --output models/onnx/fastspeech2_punjabi.onnx

# Convert to TFLite (Android)
python scripts/conversion/to_tflite.py \
    --onnx models/onnx/fastspeech2_punjabi.onnx \
    --output models/tflite/fastspeech2_punjabi.tflite

# Convert to CoreML (iOS)
python scripts/conversion/to_coreml.py \
    --onnx models/onnx/fastspeech2_punjabi.onnx \
    --output models/coreml/fastspeech2_punjabi.mlmodel
```

### 5. Evaluation

```bash
# Objective evaluation
python scripts/evaluation/objective_eval.py \
    --model models/onnx/fastspeech2_punjabi.onnx \
    --test_data tests/test_samples

# Generate test audio
python scripts/synthesize.py \
    --text "ਸਤ ਸ਼੍ਰੀ ਅਕਾਲ" \
    --model models/onnx/fastspeech2_punjabi.onnx \
    --output tests/test_audio/sample.wav
```

## Dataset Requirements

- **Format:** 22050Hz, mono, 16-bit WAV
- **Duration:**
  - Minimum: 3-5 hours
  - Recommended: 10-20 hours
  - Optimal: 30+ hours
- **Speaker:** Single speaker (professional voice actor)
- **Quality:** Studio quality, SNR > 30dB
- **Script:** Gurmukhi (Punjabi)

## Dataset Sources

1. **OpenSLR** - https://www.openslr.org
2. **Common Voice (Mozilla)** - https://commonvoice.mozilla.org
3. **Custom Recording** - Use provided recording guidelines

## Performance Targets

- **Model Size:** <20MB (quantized)
- **Inference Speed:** RTF <0.1 on mobile
- **Memory Usage:** <100MB during inference
- **Quality:** MOS >3.5/5.0
- **MCD:** <5.0 dB

## Mobile Integration

### Android (Kotlin)
See `mobile/android/` for complete integration example using TensorFlow Lite.

### iOS (Swift)
See `mobile/ios/` for complete integration example using CoreML.

## Documentation

- [Complete Pipeline Plan](MOBILE_TTS_PIPELINE_PLAN.md) - Comprehensive planning document
- [Training Guide](docs/TRAINING.md) - Detailed training instructions
- [Deployment Guide](docs/DEPLOYMENT.md) - Mobile deployment guide
- [API Documentation](docs/API.md) - Script API reference

## Contributing

Contributions are welcome! Please read the contributing guidelines before submitting PRs.

## License

[Add your license here]

## Citation

If you use this pipeline in your research, please cite:

```bibtex
@software{punjabi_mobile_tts,
  title={Punjabi Mobile TTS Pipeline},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/punjabi_tts}
}
```

## Acknowledgments

- Coqui TTS framework
- ESPnet toolkit
- Montreal Forced Aligner
- FastSpeech 2 authors
- Multi-band MelGAN authors

## Contact

For questions and support, please open an issue on GitHub