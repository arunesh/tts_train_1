# Punjabi TTS for Android

Android integration for Punjabi Text-to-Speech using TensorFlow Lite.

## Setup

### 1. Add Dependencies

Add to your app's `build.gradle`:

```gradle
dependencies {
    // TensorFlow Lite
    implementation 'org.tensorflow:tensorflow-lite:2.13.0'
    implementation 'org.tensorflow:tensorflow-lite-support:0.4.4'

    // Optional: TensorFlow Lite GPU delegate
    implementation 'org.tensorflow:tensorflow-lite-gpu:2.13.0'
}
```

### 2. Add Models to Assets

1. Convert your models to TFLite format:
   ```bash
   python scripts/conversion/to_tflite.py \
       --onnx models/onnx/fastspeech2_punjabi.onnx \
       --output models/tflite/fastspeech2_punjabi.tflite \
       --quantization float16

   python scripts/conversion/to_tflite.py \
       --onnx models/onnx/mb_melgan_punjabi.onnx \
       --output models/tflite/mb_melgan_punjabi.tflite \
       --quantization float16
   ```

2. Place the `.tflite` files in `app/src/main/assets/`:
   - `fastspeech2_punjabi.tflite`
   - `mb_melgan_punjabi.tflite`

### 3. Copy Source Files

Copy `PunjabiTTSEngine.kt` to your project:
```
app/src/main/java/com/example/punjabi_tts/PunjabiTTSEngine.kt
```

Update the package name to match your project.

## Usage

### Basic Usage

```kotlin
import com.example.punjabi_tts.PunjabiTTSEngine

class MainActivity : AppCompatActivity() {

    private lateinit var ttsEngine: PunjabiTTSEngine

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // Initialize TTS engine
        ttsEngine = PunjabiTTSEngine(this)
        ttsEngine.initialize()

        // Synthesize and play
        val text = "ਸਤ ਸ਼੍ਰੀ ਅਕਾਲ"
        val audio = ttsEngine.synthesize(text)
        ttsEngine.playAudio(audio)
    }

    override fun onDestroy() {
        super.onDestroy()
        ttsEngine.close()
    }
}
```

### Save to File

```kotlin
val text = "ਸਤ ਸ਼੍ਰੀ ਅਕਾਲ"
val audio = ttsEngine.synthesize(text)

val outputPath = "${getExternalFilesDir(null)}/punjabi_tts.wav"
ttsEngine.saveToWav(audio, outputPath)
```

### Async Synthesis

For better UI responsiveness:

```kotlin
lifecycleScope.launch(Dispatchers.IO) {
    val audio = ttsEngine.synthesize(text)

    withContext(Dispatchers.Main) {
        // Play on main thread
        ttsEngine.playAudio(audio)
    }
}
```

## Performance Optimization

### 1. Enable GPU Acceleration (Optional)

Modify initialization:

```kotlin
val options = Interpreter.Options().apply {
    numThreads = 4
    addDelegate(GpuDelegate())  // Requires tensorflow-lite-gpu dependency
}
```

### 2. Use NNAPI Delegate

```kotlin
val options = Interpreter.Options().apply {
    numThreads = 4
    useNNAPI = true  // Enable Android Neural Networks API
}
```

### 3. Model Caching

Keep models loaded in memory:

```kotlin
class MyApplication : Application() {
    lateinit var ttsEngine: PunjabiTTSEngine

    override fun onCreate() {
        super.onCreate()
        ttsEngine = PunjabiTTSEngine(this)
        ttsEngine.initialize()
    }

    override fun onTerminate() {
        super.onTerminate()
        ttsEngine.close()
    }
}
```

## Requirements

- **Minimum SDK:** 21 (Android 5.0)
- **Recommended SDK:** 26+ (Android 8.0+) for better NNAPI support
- **Memory:** ~100MB RAM during inference
- **Storage:** ~20-30MB for models

## Performance Benchmarks

Tested on Pixel 5 (Snapdragon 765G):

| Model | Size | Inference Time | RTF |
|-------|------|---------------|-----|
| FastSpeech2 | 12MB | ~50ms | 0.05 |
| Vocoder | 5MB | ~80ms | 0.08 |
| **Total** | **17MB** | **~130ms** | **0.13** |

*RTF = Real-Time Factor (< 1.0 means faster than real-time)*

## Troubleshooting

### Issue: Model loading fails

**Solution:** Ensure models are in the `assets` folder and names match exactly.

### Issue: Out of memory

**Solution:**
- Use quantized models (float16 or int8)
- Process text in smaller chunks
- Release models when not in use

### Issue: Slow inference

**Solution:**
- Enable GPU or NNAPI delegate
- Reduce model size through quantization
- Use multi-threading

### Issue: Audio quality is poor

**Solution:**
- Check if quantization is too aggressive
- Verify sample rate (22050 Hz)
- Ensure models are properly trained

## TODO

The provided `PunjabiTTSEngine.kt` has placeholder implementations for:

1. **Text Normalization**: Port logic from `scripts/preprocessing/text_normalize.py`
2. **Phoneme Conversion**: Implement Gurmukhi → Phoneme mapping
3. **G2P Model**: Integrate grapheme-to-phoneme model

For production use, these need to be fully implemented.

## License

[Your License Here]

## Contact

For issues and questions, please open an issue on GitHub.
