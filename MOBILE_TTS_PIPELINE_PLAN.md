# Mobile TTS Pipeline: Punjabi Speech Synthesis

## Executive Summary

This document outlines a complete pipeline for training and deploying a lightweight Text-to-Speech (TTS) model optimized for mobile devices (Android/iOS), with specific focus on Punjabi language synthesis.

**Key Objectives:**
- Train a high-quality TTS model for Punjabi language
- Model size < 50MB for mobile deployment
- Real-time inference on mobile CPUs
- Support for ONNX and TensorFlow Lite formats
- Scalable pipeline for additional languages

---

## 1. Architecture Selection

### 1.1 Recommended Models for Mobile Deployment

#### Option A: FastSpeech 2 (Recommended)
- **Pros:** Non-autoregressive, fast inference, smaller model size
- **Cons:** Requires duration predictor training
- **Model Size:** 15-30MB (quantized)
- **Inference Speed:** ~100x faster than real-time on mobile

#### Option B: Tacotron 2 Lite
- **Pros:** High quality, well-documented
- **Cons:** Autoregressive (slower), larger model
- **Model Size:** 30-50MB (quantized)
- **Inference Speed:** ~50x faster than real-time

#### Option C: VITS (Very lightweight variant)
- **Pros:** End-to-end, no separate vocoder needed, high quality
- **Cons:** Training complexity, longer training time
- **Model Size:** 25-40MB (quantized)
- **Inference Speed:** ~80x faster than real-time

**Recommendation:** FastSpeech 2 + Multi-band MelGAN vocoder for optimal mobile performance

### 1.2 Vocoder Selection

#### Multi-band MelGAN (Recommended)
- **Model Size:** 5-10MB
- **Quality:** High quality, mobile-optimized
- **Speed:** Real-time on mobile CPUs

#### Alternative: HiFi-GAN (Small variant)
- **Model Size:** 10-15MB
- **Quality:** Very high quality
- **Speed:** Near real-time on high-end devices

---

## 2. Dataset Collection & Preparation

### 2.1 Punjabi Dataset Sources

#### Primary Sources:
1. **OpenSLR**
   - Check for Punjabi datasets (e.g., OpenSLR-79 for Indic languages)
   - URL: https://www.openslr.org

2. **Microsoft Indic TTS Dataset**
   - May include Punjabi samples
   - URL: https://msropendata.com

3. **Google's Common Voice**
   - Community-contributed Punjabi recordings
   - URL: https://commonvoice.mozilla.org

4. **NPTEL/IIT Recordings**
   - Educational content in Punjabi
   - Requires processing and alignment

5. **Custom Recording**
   - Record 5-10 hours of single speaker
   - Use professional voice actor
   - Studio quality: 48kHz, 16-bit, mono

#### Data Requirements:
- **Minimum:** 3-5 hours of clean, single-speaker audio
- **Recommended:** 10-20 hours for production quality
- **Optimal:** 30+ hours for multi-speaker/expressive models

### 2.2 Dataset Preparation Pipeline

#### Step 1: Audio Preprocessing
```
1. Convert to 22.05kHz, 16-bit, mono WAV
2. Normalize audio levels (-23 LUFS)
3. Remove silence (threshold: -40dB)
4. Split long recordings into utterances (5-15 seconds)
5. Quality filtering: SNR > 30dB
```

#### Step 2: Text Preprocessing
```
1. Unicode normalization (NFC)
2. Punctuation normalization
3. Number expansion (123 → "ਇੱਕ ਸੌ ਤੇਈ")
4. Date/time expansion
5. Abbreviation expansion
6. Phoneme conversion (Punjabi Gurmukhi → IPA or custom phoneme set)
```

#### Step 3: Text-Audio Alignment
- Use Montreal Forced Aligner (MFA) with Punjabi acoustic model
- Or train custom alignment model using wav2vec2
- Generate word and phoneme-level alignments

#### Step 4: Feature Extraction
```
1. Mel-spectrograms (80 bins)
2. Pitch contours (F0) using YAAPT or CREPE
3. Energy values
4. Duration labels (phoneme/word level)
```

### 2.3 Data Validation
- Listen to random samples (10% of dataset)
- Check alignment accuracy (manual verification of 100 samples)
- Verify text normalization correctness
- Check for audio artifacts (clipping, noise)

---

## 3. Training Infrastructure

### 3.1 Hardware Requirements

#### Minimum Setup:
- GPU: NVIDIA RTX 3060 (12GB VRAM)
- RAM: 32GB
- Storage: 500GB SSD
- Training time: ~2-3 days

#### Recommended Setup:
- GPU: NVIDIA A100 (40GB) or RTX 4090
- RAM: 64GB
- Storage: 1TB NVMe SSD
- Training time: ~8-12 hours

#### Cloud Options:
- Google Colab Pro+ (A100 runtime)
- AWS EC2 p3.2xlarge (V100)
- Lambda Labs (RTX 4090)
- Paperspace Gradient (A100)

### 3.2 Software Stack

```
- Python 3.9+
- PyTorch 2.0+
- CUDA 11.8+
- TensorFlow 2.13+ (for TFLite conversion)
- ONNX Runtime 1.15+

Libraries:
- Coqui TTS (or ESPnet for FastSpeech2)
- librosa / torchaudio
- phonemizer
- Montreal Forced Aligner
- onnx / onnxruntime
- tensorflow (for TFLite)
```

### 3.3 Training Framework Selection

#### Option A: Coqui TTS (Recommended for beginners)
- Pre-built recipes
- Active community
- Easy configuration

#### Option B: ESPnet
- Research-grade quality
- More control over training
- Better for FastSpeech2

#### Option C: Custom PyTorch Implementation
- Maximum flexibility
- Requires more expertise
- Better for research/customization

---

## 4. Training Pipeline

### 4.1 Phase 1: Acoustic Model Training (FastSpeech 2)

#### Pre-training (Optional but Recommended):
```
1. Use pre-trained multilingual model (Hindi/Indic languages)
2. Fine-tune on Punjabi dataset
3. Reduces training time by 50-70%
```

#### Training Configuration:
```yaml
model:
  type: FastSpeech2
  encoder_layers: 4  # Reduced from 6 for mobile
  decoder_layers: 4  # Reduced from 6 for mobile
  hidden_size: 256   # Standard size
  attention_heads: 2
  ffn_size: 1024
  dropout: 0.2

training:
  batch_size: 32
  learning_rate: 0.0001
  optimizer: AdamW
  scheduler: NoamLR
  max_epochs: 200-300
  gradient_clip: 1.0

data:
  sample_rate: 22050
  hop_length: 256
  win_length: 1024
  n_mels: 80

phoneme:
  type: custom_punjabi  # Or IPA
  add_blank: true
```

#### Training Steps:
```
1. Initialize model with random weights (or load pretrained)
2. Train duration predictor (50 epochs)
3. Train acoustic model with ground truth durations (100 epochs)
4. Fine-tune end-to-end (50-100 epochs)
5. Monitor validation loss, MCD (Mel Cepstral Distortion)
```

#### Checkpointing Strategy:
- Save every 10 epochs
- Keep top 5 checkpoints by validation loss
- Early stopping: patience = 20 epochs

### 4.2 Phase 2: Vocoder Training (Multi-band MelGAN)

#### Training Configuration:
```yaml
model:
  type: MultiBandMelGAN
  generator:
    channels: 384      # Reduced for mobile
    kernel_size: 7
    upsample_scales: [8, 8, 4]
    stacks: 3

  discriminator:
    scales: 3
    downsample_scales: [4, 4, 4]

training:
  batch_size: 16
  learning_rate: 0.0001
  epochs: 200-300

loss:
  adversarial_loss: hinge
  feature_matching: true
  mel_loss_weight: 45.0
```

#### Training Steps:
```
1. Generate mel-spectrograms from training audio
2. Train generator (adversarial + feature matching + mel loss)
3. Train discriminator
4. Fine-tune for mobile (knowledge distillation optional)
5. Monitor MOS (Mean Opinion Score) via subjective tests
```

### 4.3 Optimization Techniques

#### Model Compression:
1. **Pruning:** Remove 30-40% least important weights
2. **Quantization:** INT8 quantization (4x size reduction)
3. **Knowledge Distillation:** Train smaller student model from teacher
4. **Layer Fusion:** Combine consecutive operations

#### Mobile-Specific Optimizations:
- Replace LayerNorm with GroupNorm or InstanceNorm
- Use depthwise separable convolutions
- Reduce model depth (fewer layers)
- Smaller hidden dimensions

---

## 5. Model Conversion & Optimization

### 5.1 ONNX Conversion (For Both Platforms)

#### FastSpeech2 Acoustic Model:
```python
# Export to ONNX
import torch.onnx

dummy_input = {
    'text': torch.randint(0, 100, (1, 50)),
    'text_length': torch.tensor([50])
}

torch.onnx.export(
    acoustic_model,
    dummy_input,
    "fastspeech2_punjabi.onnx",
    export_params=True,
    opset_version=15,
    do_constant_folding=True,
    input_names=['text', 'text_length'],
    output_names=['mel', 'duration'],
    dynamic_axes={
        'text': {1: 'text_seq_len'},
        'mel': {1: 'mel_seq_len'}
    }
)
```

#### Vocoder Model:
```python
torch.onnx.export(
    vocoder,
    torch.randn(1, 80, 100),  # mel-spectrogram
    "mb_melgan_punjabi.onnx",
    opset_version=15,
    input_names=['mel'],
    output_names=['audio'],
    dynamic_axes={'mel': {2: 'mel_frames'}}
)
```

#### ONNX Optimization:
```python
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic

# Quantize to INT8
quantize_dynamic(
    "fastspeech2_punjabi.onnx",
    "fastspeech2_punjabi_int8.onnx",
    weight_type=QuantType.QUInt8
)
```

### 5.2 TensorFlow Lite Conversion (For Android)

#### Convert PyTorch → TensorFlow → TFLite:
```python
# Step 1: PyTorch to ONNX (done above)

# Step 2: ONNX to TensorFlow
import onnx
from onnx_tf.backend import prepare

onnx_model = onnx.load("fastspeech2_punjabi.onnx")
tf_rep = prepare(onnx_model)
tf_rep.export_graph("fastspeech2_punjabi_tf")

# Step 3: TensorFlow to TFLite
import tensorflow as tf

converter = tf.lite.TFLiteConverter.from_saved_model("fastspeech2_punjabi_tf")

# Optimization
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]  # or tf.int8

tflite_model = converter.convert()

with open("fastspeech2_punjabi.tflite", "wb") as f:
    f.write(tflite_model)
```

### 5.3 CoreML Conversion (For iOS)

#### Convert to CoreML:
```python
import coremltools as ct

# Convert from ONNX
mlmodel = ct.converters.onnx.convert(
    model="fastspeech2_punjabi.onnx",
    minimum_deployment_target=ct.target.iOS15
)

# Quantize
mlmodel_quantized = ct.models.neural_network.quantization_utils.quantize_weights(
    mlmodel, nbits=8
)

mlmodel_quantized.save("fastspeech2_punjabi.mlmodel")
```

### 5.4 Model Size Comparison

| Format | Acoustic Model | Vocoder | Total |
|--------|---------------|---------|-------|
| PyTorch (FP32) | 45MB | 18MB | 63MB |
| ONNX (FP32) | 42MB | 17MB | 59MB |
| ONNX (INT8) | 12MB | 5MB | 17MB |
| TFLite (FP16) | 23MB | 9MB | 32MB |
| TFLite (INT8) | 12MB | 5MB | 17MB |
| CoreML (FP16) | 23MB | 9MB | 32MB |

**Target:** < 20MB for production deployment

---

## 6. Mobile Integration

### 6.1 Android Integration (Kotlin)

#### Dependencies (build.gradle):
```gradle
dependencies {
    implementation 'org.tensorflow:tensorflow-lite:2.13.0'
    // OR
    implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.15.0'
}
```

#### Inference Engine:
```kotlin
class PunjabiTTS {
    private lateinit var acousticModel: Interpreter
    private lateinit var vocoder: Interpreter

    fun initialize(context: Context) {
        acousticModel = Interpreter(loadModelFile("fastspeech2_punjabi.tflite"))
        vocoder = Interpreter(loadModelFile("mb_melgan_punjabi.tflite"))
    }

    fun synthesize(text: String): ShortArray {
        // 1. Text to phonemes
        val phonemes = textToPhonemes(text)

        // 2. Phonemes to mel-spectrogram
        val mel = acousticModel.run(phonemes)

        // 3. Mel to audio
        val audio = vocoder.run(mel)

        return audio
    }
}
```

### 6.2 iOS Integration (Swift)

#### Dependencies:
```swift
import CoreML
import AVFoundation
// OR
import onnxruntime_objc
```

#### Inference Engine:
```swift
class PunjabiTTS {
    private var acousticModel: MLModel?
    private var vocoder: MLModel?

    func initialize() {
        acousticModel = try? fastspeech2_punjabi(configuration: .init())
        vocoder = try? mb_melgan_punjabi(configuration: .init())
    }

    func synthesize(text: String) -> [Float] {
        // 1. Text to phonemes
        let phonemes = textToPhonemes(text)

        // 2. Phonemes to mel
        let mel = acousticModel?.prediction(from: phonemes)

        // 3. Mel to audio
        let audio = vocoder?.prediction(from: mel)

        return audio
    }
}
```

### 6.3 Performance Optimization

#### CPU Optimization:
- Use NEON instructions (ARM)
- Multi-threading for longer texts
- Chunk processing for memory efficiency

#### Memory Management:
- Lazy loading of models
- Memory-mapped model files
- Release intermediate tensors

#### Caching:
- Cache common phrases
- Pre-compute phoneme sequences
- LRU cache for recent syntheses

---

## 7. Punjabi-Specific Considerations

### 7.1 Phoneme Set Design

#### Gurmukhi Characters:
```
Vowels: ਅ ਆ ਇ ਈ ਉ ਊ ਏ ਐ ਓ ਔ
Consonants: ਕ ਖ ਗ ਘ ਙ ਚ ਛ ਜ ਝ ਞ ਟ ਠ ਡ ਢ ਣ ਤ ਥ ਦ ਧ ਨ ਪ ਫ ਬ ਭ ਮ ਯ ਰ ਲ ਵ ੜ ਸ ਹ
Matras: ਾ ਿ ੀ ੁ ੂ ੇ ੈ ੋ ੌ
Special: ੰ ੱ ੍
```

#### Phoneme Mapping:
- Map Gurmukhi to IPA or custom phoneme set
- Handle gemination (ੱ - addak)
- Handle nasalization (ੰ - tippi, ਂ - bindi)
- Tone markers (if needed for dialectal variation)

### 7.2 Text Normalization Rules

#### Number Expansion:
```
123 → "ਇੱਕ ਸੌ ਤੇਈ"
2.5 → "ਢਾਈ" or "ਦੋ ਦਸ਼ਮਲਵ ਪੰਜ"
1,000 → "ਇੱਕ ਹਜ਼ਾਰ"
```

#### Date/Time:
```
15/08/1947 → "ਪੰਦਰਾਂ ਅਗਸਤ ਊਣੀ ਸੌ ਸੈਂਤਾਲੀ"
10:30 → "ਦਸ ਵੱਜ ਕੇ ਤੀਹ ਮਿੰਟ"
```

#### Abbreviations:
```
ਡਾ. → "ਡਾਕਟਰ"
ਸ਼੍ਰੀ → "ਸ਼੍ਰੀ" (keep as is)
ਕਿ.ਮੀ. → "ਕਿਲੋਮੀਟਰ"
```

### 7.3 Prosody Modeling

#### Stress Patterns:
- Punjabi typically has stress on first syllable
- Model stress in acoustic features

#### Tone (if applicable):
- Eastern Punjabi: tonal (high, mid, low)
- Western Punjabi: non-tonal
- Choose based on target dialect

#### Intonation:
- Question intonation (rising)
- Statement intonation (falling)
- Emphasis patterns

---

## 8. Evaluation Metrics

### 8.1 Objective Metrics

1. **Mel Cepstral Distortion (MCD)**
   - Target: < 5.0 dB
   - Measures spectral similarity

2. **F0 RMSE**
   - Target: < 20 Hz
   - Measures pitch accuracy

3. **Duration Error**
   - Target: < 10%
   - Measures timing accuracy

4. **Real-Time Factor (RTF)**
   - Target: < 0.1 on mobile
   - Measures inference speed

### 8.2 Subjective Metrics

1. **Mean Opinion Score (MOS)**
   - Target: > 3.5/5.0
   - 20+ listeners rating 50+ samples

2. **Intelligibility**
   - Word Error Rate (WER) via ASR
   - Target: < 5%

3. **Naturalness**
   - Comparison with human speech
   - ABX preference test

### 8.3 Mobile-Specific Metrics

1. **Model Size:** < 20MB total
2. **Peak Memory:** < 100MB
3. **Battery Impact:** < 5% per minute of synthesis
4. **Cold Start Time:** < 500ms
5. **Inference Time:** 1 second of audio in < 100ms

---

## 9. Implementation Timeline

### Phase 1: Data Collection (Weeks 1-3)
- [ ] Identify and download existing Punjabi datasets
- [ ] Set up recording infrastructure (if custom recording)
- [ ] Record 10-20 hours of speech
- [ ] Initial quality check

### Phase 2: Data Preparation (Weeks 4-5)
- [ ] Audio preprocessing and normalization
- [ ] Text normalization and cleaning
- [ ] Forced alignment (MFA setup + training)
- [ ] Feature extraction (mels, pitch, energy)
- [ ] Train/validation/test split (80/10/10)

### Phase 3: Model Training (Weeks 6-9)
- [ ] Set up training environment (GPU machine/cloud)
- [ ] Install dependencies (PyTorch, Coqui TTS, etc.)
- [ ] Train duration predictor (Week 6)
- [ ] Train FastSpeech2 acoustic model (Weeks 6-7)
- [ ] Train Multi-band MelGAN vocoder (Weeks 7-8)
- [ ] Fine-tuning and optimization (Week 9)

### Phase 4: Model Optimization (Weeks 10-11)
- [ ] Model pruning experiments
- [ ] Quantization (INT8, FP16)
- [ ] Knowledge distillation (optional)
- [ ] Benchmark on target devices

### Phase 5: Model Conversion (Week 12)
- [ ] Convert to ONNX
- [ ] Convert to TensorFlow Lite
- [ ] Convert to CoreML
- [ ] Optimize converted models
- [ ] Validate output quality

### Phase 6: Mobile Integration (Weeks 13-14)
- [ ] Android app development
- [ ] iOS app development
- [ ] Performance profiling
- [ ] UI/UX implementation

### Phase 7: Testing & Evaluation (Weeks 15-16)
- [ ] Objective evaluation (MCD, F0, RTF)
- [ ] Subjective evaluation (MOS tests)
- [ ] Mobile performance testing
- [ ] Bug fixes and refinements

### Phase 8: Deployment (Week 17+)
- [ ] Final optimization
- [ ] Documentation
- [ ] App store submission (if applicable)
- [ ] Monitoring and feedback collection

**Total Estimated Time:** 17-20 weeks

---

## 10. Punjabi TTS Training Recipe

### Quick Start Recipe

#### Step 1: Environment Setup
```bash
# Create conda environment
conda create -n punjabi_tts python=3.9
conda activate punjabi_tts

# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install TTS  # Coqui TTS
pip install librosa soundfile phonemizer
pip install onnx onnxruntime tensorflow coremltools
pip install montreal-forced-aligner
```

#### Step 2: Dataset Preparation
```bash
# Directory structure
punjabi_tts/
├── dataset/
│   ├── wavs/          # Audio files (22050Hz, mono, 16-bit)
│   ├── metadata.csv   # Format: filename|text|normalized_text
│   └── phonemes/      # Phoneme sequences
├── configs/
│   ├── fastspeech2.yaml
│   └── vocoder.yaml
└── outputs/
```

#### Step 3: Text Normalization Script
```python
# text_normalizer.py
import re

class PunjabiNormalizer:
    def __init__(self):
        self.number_map = {
            '0': 'ਜ਼ੀਰੋ', '1': 'ਇੱਕ', '2': 'ਦੋ',
            # ... complete mapping
        }

    def normalize(self, text):
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text).strip()

        # Expand numbers
        text = self.expand_numbers(text)

        # Expand abbreviations
        text = self.expand_abbreviations(text)

        # Normalize punctuation
        text = self.normalize_punctuation(text)

        return text
```

#### Step 4: Training Configuration

**fastspeech2_punjabi.yaml:**
```yaml
model_name: fastspeech2_punjabi

audio:
  sample_rate: 22050
  hop_length: 256
  win_length: 1024
  n_mels: 80
  mel_fmin: 0
  mel_fmax: 8000

model:
  encoder_hidden: 256
  encoder_layers: 4
  decoder_hidden: 256
  decoder_layers: 4
  n_heads: 2
  dropout: 0.2

training:
  batch_size: 32
  epochs: 300
  learning_rate: 0.0001
  warmup_steps: 4000

dataset:
  path: "./dataset"
  metadata: "metadata.csv"
  text_cleaner: "punjabi_cleaners"
  phoneme_language: "pa"  # Punjabi
```

#### Step 5: Training Commands
```bash
# Train acoustic model
python -m TTS.bin.train_tts \
  --config_path configs/fastspeech2_punjabi.yaml \
  --output_path outputs/fastspeech2

# Train vocoder
python -m TTS.bin.train_vocoder \
  --config_path configs/mb_melgan.yaml \
  --output_path outputs/vocoder

# Monitor training
tensorboard --logdir outputs/
```

#### Step 6: Model Conversion
```bash
# Export to ONNX
python scripts/export_onnx.py \
  --checkpoint outputs/fastspeech2/best_model.pth \
  --config configs/fastspeech2_punjabi.yaml \
  --output models/fastspeech2_punjabi.onnx

# Convert to TFLite
python scripts/convert_tflite.py \
  --onnx_model models/fastspeech2_punjabi.onnx \
  --output models/fastspeech2_punjabi.tflite

# Convert to CoreML
python scripts/convert_coreml.py \
  --onnx_model models/fastspeech2_punjabi.onnx \
  --output models/fastspeech2_punjabi.mlmodel
```

#### Step 7: Testing
```bash
# Synthesize test samples
python scripts/synthesize.py \
  --text "ਸਤ ਸ਼੍ਰੀ ਅਕਾਲ, ਇਹ ਇੱਕ ਟੈਸਟ ਹੈ" \
  --model models/fastspeech2_punjabi.onnx \
  --vocoder models/mb_melgan_punjabi.onnx \
  --output test.wav
```

---

## 11. Potential Challenges & Solutions

### Challenge 1: Limited Punjabi Dataset
**Solutions:**
- Use data augmentation (speed, pitch perturbation)
- Transfer learning from Hindi/Urdu models
- Multi-speaker training with 2-3 speakers
- Synthetic data generation (careful!)

### Challenge 2: Gurmukhi Script Complexity
**Solutions:**
- Robust Unicode normalization
- Comprehensive phoneme mapping
- Handle matras and special characters correctly
- Extensive testing of text normalization

### Challenge 3: Mobile Performance
**Solutions:**
- Aggressive quantization (INT8)
- Model pruning (30-40%)
- Layer reduction
- Use mobile-optimized operations

### Challenge 4: Real-time Inference
**Solutions:**
- Streaming synthesis (chunk-based)
- Model caching
- Optimize vocoder (biggest bottleneck)
- Hardware acceleration (GPU/NPU if available)

### Challenge 5: Quality vs Size Tradeoff
**Solutions:**
- Start with larger model, compress iteratively
- Use knowledge distillation
- A/B test different compression levels
- Target MOS > 3.5 as minimum

---

## 12. Resources & References

### Datasets
- OpenSLR: https://www.openslr.org
- Common Voice: https://commonvoice.mozilla.org
- LDC (Linguistic Data Consortium): https://www.ldc.upenn.edu

### Frameworks & Tools
- Coqui TTS: https://github.com/coqui-ai/TTS
- ESPnet: https://github.com/espnet/espnet
- Montreal Forced Aligner: https://montreal-forced-aligner.readthedocs.io
- ONNX: https://onnx.ai
- TensorFlow Lite: https://www.tensorflow.org/lite

### Papers
1. FastSpeech 2: "FastSpeech 2: Fast and High-Quality End-to-End Text to Speech"
2. Multi-band MelGAN: "Multi-band MelGAN: Faster Waveform Generation for High-Quality Text-to-Speech"
3. VITS: "Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech"

### Mobile Deployment
- TFLite Guide: https://www.tensorflow.org/lite/guide
- CoreML: https://developer.apple.com/documentation/coreml
- ONNX Runtime Mobile: https://onnxruntime.ai/docs/tutorials/mobile/

---

## 13. Success Criteria

### Technical Criteria
- [ ] Model size < 20MB (combined acoustic + vocoder)
- [ ] Inference speed: RTF < 0.1 on mid-range phones
- [ ] Memory usage < 100MB during inference
- [ ] Cold start time < 500ms
- [ ] MCD < 5.0 dB
- [ ] MOS > 3.5/5.0

### Functional Criteria
- [ ] Correctly synthesizes all Gurmukhi characters
- [ ] Proper handling of matras and special markers
- [ ] Number and date expansion works correctly
- [ ] Natural prosody and intonation
- [ ] Consistent voice quality across utterances

### Deployment Criteria
- [ ] Successfully runs on Android 8.0+
- [ ] Successfully runs on iOS 13.0+
- [ ] No crashes or memory leaks
- [ ] Acceptable battery consumption
- [ ] Offline functionality (no internet required)

---

## 14. Next Steps

1. **Review and approve this plan**
2. **Set up development environment**
3. **Begin dataset collection/acquisition**
4. **Implement data preprocessing pipeline**
5. **Start model training experiments**
6. **Iterate and optimize**

---

## Appendix A: Directory Structure

```
punjabi_tts_pipeline/
├── data/
│   ├── raw/                    # Raw audio files
│   ├── processed/              # Processed audio (22050Hz)
│   ├── metadata/               # Text transcriptions
│   └── alignments/             # Forced alignment outputs
├── configs/
│   ├── fastspeech2.yaml
│   ├── vocoder.yaml
│   └── preprocessing.yaml
├── scripts/
│   ├── preprocessing/
│   │   ├── audio_process.py
│   │   ├── text_normalize.py
│   │   └── forced_align.py
│   ├── training/
│   │   ├── train_acoustic.py
│   │   └── train_vocoder.py
│   ├── conversion/
│   │   ├── to_onnx.py
│   │   ├── to_tflite.py
│   │   └── to_coreml.py
│   └── evaluation/
│       ├── objective_eval.py
│       └── subjective_eval.py
├── models/
│   ├── checkpoints/
│   ├── onnx/
│   ├── tflite/
│   └── coreml/
├── mobile/
│   ├── android/
│   └── ios/
├── tests/
│   ├── test_samples.txt
│   └── test_audio/
└── docs/
    ├── API.md
    ├── TRAINING.md
    └── DEPLOYMENT.md
```

---

## Appendix B: Phoneme Set for Punjabi

```
# Consonants (38)
p, pʰ, b, bʰ, m, f, v, w
t, tʰ, d, dʰ, n, r, ɾ, l
ʈ, ʈʰ, ɖ, ɖʰ, ɳ, ɽ
c, cʰ, ɟ, ɟʰ, ɲ, j
k, kʰ, ɡ, ɡʰ, ŋ
s, z, ʃ, x, ɣ, h, ɦ

# Vowels (10)
ə, aː, ɪ, iː, ʊ, uː, e, ɛː, o, ɔː

# Special
SIL (silence), SP (short pause)
```

---

**Document Version:** 1.0
**Last Updated:** 2025-11-17
**Author:** Mobile TTS Pipeline Team
**Status:** Planning Phase
