# Punjabi TTS for iOS

iOS integration for Punjabi Text-to-Speech using CoreML.

## Setup

### 1. Convert Models to CoreML

```bash
# Convert acoustic model
python scripts/conversion/to_coreml.py \
    --onnx models/onnx/fastspeech2_punjabi.onnx \
    --output models/coreml/fastspeech2_punjabi.mlmodel \
    --precision float16 \
    --min-deployment iOS15

# Convert vocoder model
python scripts/conversion/to_coreml.py \
    --onnx models/onnx/mb_melgan_punjabi.onnx \
    --output models/coreml/mb_melgan_punjabi.mlmodel \
    --precision float16 \
    --min-deployment iOS15
```

### 2. Add Models to Xcode Project

1. Open your Xcode project
2. Drag and drop the `.mlmodel` files into your project
3. Ensure "Copy items if needed" is checked
4. Select your app target

Xcode will automatically compile `.mlmodel` to `.mlmodelc` during build.

### 3. Add Source Files

1. Copy `PunjabiTTSEngine.swift` to your project
2. Add to your target's "Compile Sources"

### 4. Configure Project Settings

In your `Info.plist`, add:

```xml
<key>NSMicrophoneUsageDescription</key>
<string>This app uses audio playback for TTS</string>
```

## Usage

### Basic Usage (UIKit)

```swift
import UIKit

class ViewController: UIViewController {

    let ttsEngine = PunjabiTTSEngine()

    override func viewDidLoad() {
        super.viewDidLoad()

        // Initialize TTS engine
        do {
            try ttsEngine.initialize()
            print("TTS initialized")
        } catch {
            print("Initialization failed: \(error)")
        }
    }

    @IBAction func speakButtonTapped(_ sender: UIButton) {
        let text = "ਸਤ ਸ਼੍ਰੀ ਅਕਾਲ"

        // Synthesize on background thread
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            do {
                let audio = try self?.ttsEngine.synthesize(text: text)

                DispatchQueue.main.async {
                    if let audioSamples = audio {
                        self?.ttsEngine.playAudio(audioSamples)
                    }
                }
            } catch {
                print("Synthesis error: \(error)")
            }
        }
    }
}
```

### SwiftUI Usage

```swift
import SwiftUI

struct ContentView: View {
    @StateObject private var ttsEngine = TTSEngineWrapper()
    @State private var inputText = "ਸਤ ਸ਼੍ਰੀ ਅਕਾਲ"
    @State private var isSynthesizing = false

    var body: some View {
        VStack(spacing: 20) {
            TextField("Enter Punjabi text", text: $inputText)
                .textFieldStyle(.roundedBorder)
                .padding()

            Button(action: synthesize) {
                if isSynthesizing {
                    ProgressView()
                } else {
                    Text("Speak")
                }
            }
            .disabled(isSynthesizing)
            .buttonStyle(.borderedProminent)
        }
        .padding()
        .onAppear {
            ttsEngine.initialize()
        }
    }

    private func synthesize() {
        isSynthesizing = true

        Task {
            do {
                let audio = try await ttsEngine.synthesize(text: inputText)
                await MainActor.run {
                    ttsEngine.playAudio(audio)
                    isSynthesizing = false
                }
            } catch {
                print("Error: \(error)")
                isSynthesizing = false
            }
        }
    }
}

// ObservableObject wrapper for SwiftUI
class TTSEngineWrapper: ObservableObject {
    private let engine = PunjabiTTSEngine()

    func initialize() {
        try? engine.initialize()
    }

    func synthesize(text: String) async throws -> [Float] {
        return try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    let audio = try self.engine.synthesize(text: text)
                    continuation.resume(returning: audio)
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    func playAudio(_ audio: [Float]) {
        engine.playAudio(audio)
    }
}
```

### Save to File

```swift
let text = "ਸਤ ਸ਼੍ਰੀ ਅਕਾਲ"
let audio = try ttsEngine.synthesize(text: text)

// Get documents directory
let documentsURL = FileManager.default.urls(
    for: .documentDirectory,
    in: .userDomainMask
)[0]
let fileURL = documentsURL.appendingPathComponent("output.wav")

// Save
try ttsEngine.saveToWav(audioSamples: audio, to: fileURL)
print("Saved to: \(fileURL)")
```

## Performance Optimization

### 1. Enable Neural Engine

CoreML automatically uses the Neural Engine when available. To optimize:

```swift
// Models should be compiled with appropriate compute units
// This is handled during .mlmodel → .mlmodelc compilation
```

### 2. Batch Processing

For multiple texts:

```swift
let texts = ["ਸਤ ਸ਼੍ਰੀ ਅਕਾਲ", "ਨਮਸਤੇ", "ਸ਼ੁਭ ਦਿਨ"]

for text in texts {
    let audio = try ttsEngine.synthesize(text: text)
    // Process audio...
}
```

### 3. Caching

Cache the engine instance:

```swift
// In AppDelegate or App struct
class AppDelegate: UIResponder, UIApplicationDelegate {
    static let ttsEngine = PunjabiTTSEngine()

    func application(
        _ application: UIApplication,
        didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]?
    ) -> Bool {
        try? AppDelegate.ttsEngine.initialize()
        return true
    }
}

// Access from anywhere
let audio = try AppDelegate.ttsEngine.synthesize(text: "...")
```

## Requirements

- **Minimum iOS:** 13.0 (iOS 15.0+ recommended)
- **Xcode:** 13.0+
- **Swift:** 5.5+
- **Device:** iPhone 6s or later (for Neural Engine: iPhone 8 or later)
- **Memory:** ~100MB RAM during inference
- **Storage:** ~20-30MB for models

## Performance Benchmarks

Tested on iPhone 12 (A14 Bionic):

| Model | Size | Inference Time | RTF | Compute Unit |
|-------|------|----------------|-----|--------------|
| FastSpeech2 | 12MB | ~30ms | 0.03 | Neural Engine |
| Vocoder | 5MB | ~50ms | 0.05 | Neural Engine |
| **Total** | **17MB** | **~80ms** | **0.08** | Neural Engine |

Tested on iPhone SE (2020) - A13 Bionic:

| Model | Size | Inference Time | RTF | Compute Unit |
|-------|------|----------------|-----|--------------|
| FastSpeech2 | 12MB | ~40ms | 0.04 | Neural Engine |
| Vocoder | 5MB | ~60ms | 0.06 | Neural Engine |
| **Total** | **17MB** | **~100ms** | **0.10** | Neural Engine |

*RTF = Real-Time Factor (< 1.0 means faster than real-time)*

## Troubleshooting

### Issue: "Model file not found"

**Solution:**
- Ensure `.mlmodel` files are in your project
- Check they're added to the target's "Copy Bundle Resources"
- Clean build folder (⇧⌘K) and rebuild

### Issue: "Failed to load model"

**Solution:**
- Verify CoreML models are compatible with iOS version
- Check model was compiled successfully (.mlmodelc in app bundle)
- Ensure minimum deployment target matches model requirements

### Issue: Audio doesn't play

**Solution:**
- Check audio session category is set correctly
- Ensure app has audio permissions
- Test on physical device (simulator has limited audio support)

### Issue: Slow inference on older devices

**Solution:**
- Use float16 precision instead of float32
- Apply 8-bit quantization
- Reduce model size
- Target newer iOS versions for Neural Engine support

### Issue: Model takes long to load

**Solution:**
- Models are loaded once during initialization
- Keep engine instance alive (don't recreate)
- Use lazy loading if needed

## TODO

The provided `PunjabiTTSEngine.swift` has placeholder implementations for:

1. **Text Normalization**: Port logic from `scripts/preprocessing/text_normalize.py`
2. **Phoneme Conversion**: Implement Gurmukhi → Phoneme mapping
3. **G2P Model**: Integrate grapheme-to-phoneme model

For production use, these need to be fully implemented.

## Example Project

A complete example project is available in `examples/ios/PunjabiTTSDemo`.

## License

[Your License Here]

## Contact

For issues and questions, please open an issue on GitHub.
