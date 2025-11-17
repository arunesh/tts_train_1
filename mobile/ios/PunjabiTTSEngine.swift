/**
 * Punjabi TTS Engine for iOS
 *
 * This class provides a complete TTS engine for Punjabi language using CoreML models.
 * It handles text normalization, phoneme conversion, and audio synthesis.
 *
 * Usage:
 *   let tts = PunjabiTTSEngine()
 *   try tts.initialize()
 *   let audio = try tts.synthesize(text: "ਸਤ ਸ਼੍ਰੀ ਅਕਾਲ")
 *   tts.playAudio(audio)
 */

import Foundation
import CoreML
import AVFoundation
import Accelerate

enum TTSError: Error {
    case modelNotFound
    case modelNotLoaded
    case initializationFailed
    case synthesisError(String)
    case audioPlaybackError
}

class PunjabiTTSEngine {

    // MARK: - Properties

    private var acousticModel: MLModel?
    private var vocoderModel: MLModel?
    private let textNormalizer = PunjabiTextNormalizer()
    private let phonemeConverter = PunjabiPhonemeConverter()

    // Audio configuration (must match training config)
    private let sampleRate: Double = 22050
    private let hopLength: Int = 256
    private let nMels: Int = 80

    // Model file names (place in app bundle)
    private let acousticModelName = "fastspeech2_punjabi"
    private let vocoderModelName = "mb_melgan_punjabi"

    // Audio engine for playback
    private var audioEngine: AVAudioEngine?
    private var playerNode: AVAudioPlayerNode?

    // MARK: - Initialization

    init() {
        setupAudioEngine()
    }

    /**
     * Initialize the TTS engine by loading CoreML models.
     */
    func initialize() throws {
        // Load acoustic model
        guard let acousticURL = Bundle.main.url(
            forResource: acousticModelName,
            withExtension: "mlmodelc"
        ) else {
            throw TTSError.modelNotFound
        }

        do {
            acousticModel = try MLModel(contentsOf: acousticURL)
        } catch {
            throw TTSError.initializationFailed
        }

        // Load vocoder model
        guard let vocoderURL = Bundle.main.url(
            forResource: vocoderModelName,
            withExtension: "mlmodelc"
        ) else {
            throw TTSError.modelNotFound
        }

        do {
            vocoderModel = try MLModel(contentsOf: vocoderURL)
        } catch {
            throw TTSError.initializationFailed
        }

        print("TTS Engine initialized successfully")
    }

    // MARK: - Synthesis

    /**
     * Synthesize speech from Punjabi text.
     *
     * - Parameter text: Punjabi text (Gurmukhi script)
     * - Returns: Audio samples as [Float]
     */
    func synthesize(text: String) throws -> [Float] {
        guard acousticModel != nil, vocoderModel != nil else {
            throw TTSError.modelNotLoaded
        }

        // Step 1: Normalize text
        let normalizedText = textNormalizer.normalize(text)

        // Step 2: Convert to phonemes
        let phonemeIds = try phonemeConverter.textToPhonemeIds(normalizedText)

        // Step 3: Generate mel-spectrogram
        let mel = try generateMelSpectrogram(phonemeIds: phonemeIds)

        // Step 4: Generate audio from mel-spectrogram
        let audio = try melToAudio(mel: mel)

        return audio
    }

    /**
     * Generate mel-spectrogram from phoneme IDs using acoustic model.
     */
    private func generateMelSpectrogram(phonemeIds: [Int]) throws -> MLMultiArray {
        guard let model = acousticModel else {
            throw TTSError.modelNotLoaded
        }

        // Prepare input
        let inputShape = [1, phonemeIds.count] as [NSNumber]
        let inputArray = try MLMultiArray(shape: inputShape, dataType: .int32)

        for (index, id) in phonemeIds.enumerated() {
            inputArray[index] = NSNumber(value: id)
        }

        // Create feature provider
        let inputFeatures = try MLDictionaryFeatureProvider(dictionary: [
            "text": MLFeatureValue(multiArray: inputArray)
        ])

        // Run inference
        let output = try model.prediction(from: inputFeatures)

        // Extract mel-spectrogram output
        // Output name depends on your model - adjust as needed
        guard let melFeature = output.featureValue(for: "mel_output"),
              let melArray = melFeature.multiArrayValue else {
            throw TTSError.synthesisError("Failed to extract mel-spectrogram")
        }

        return melArray
    }

    /**
     * Generate audio waveform from mel-spectrogram using vocoder.
     */
    private func melToAudio(mel: MLMultiArray) throws -> [Float] {
        guard let model = vocoderModel else {
            throw TTSError.modelNotLoaded
        }

        // Create feature provider
        let inputFeatures = try MLDictionaryFeatureProvider(dictionary: [
            "mel": MLFeatureValue(multiArray: mel)
        ])

        // Run inference
        let output = try model.prediction(from: inputFeatures)

        // Extract audio output
        guard let audioFeature = output.featureValue(for: "audio"),
              let audioArray = audioFeature.multiArrayValue else {
            throw TTSError.synthesisError("Failed to extract audio")
        }

        // Convert MLMultiArray to [Float]
        return convertMLMultiArrayToFloatArray(audioArray)
    }

    // MARK: - Audio Playback

    private func setupAudioEngine() {
        audioEngine = AVAudioEngine()
        playerNode = AVAudioPlayerNode()

        if let engine = audioEngine, let player = playerNode {
            engine.attach(player)
        }
    }

    /**
     * Play synthesized audio.
     *
     * - Parameter audioSamples: Audio samples as [Float]
     */
    func playAudio(_ audioSamples: [Float]) {
        guard let engine = audioEngine, let player = playerNode else {
            print("Audio engine not initialized")
            return
        }

        // Create audio format
        let audioFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: sampleRate,
            channels: 1,
            interleaved: false
        )!

        // Create audio buffer
        guard let buffer = AVAudioPCMBuffer(
            pcmFormat: audioFormat,
            frameCapacity: AVAudioFrameCount(audioSamples.count)
        ) else {
            print("Failed to create audio buffer")
            return
        }

        buffer.frameLength = AVAudioFrameCount(audioSamples.count)

        // Copy audio data to buffer
        if let channelData = buffer.floatChannelData {
            for i in 0..<audioSamples.count {
                channelData[0][i] = audioSamples[i]
            }
        }

        // Setup audio session
        do {
            try AVAudioSession.sharedInstance().setCategory(.playback, mode: .default)
            try AVAudioSession.sharedInstance().setActive(true)
        } catch {
            print("Failed to setup audio session: \(error)")
            return
        }

        // Connect and start engine
        engine.connect(player, to: engine.mainMixerNode, format: audioFormat)

        do {
            if !engine.isRunning {
                try engine.start()
            }

            // Schedule and play buffer
            player.scheduleBuffer(buffer) {
                print("Audio playback completed")
            }

            player.play()

        } catch {
            print("Audio playback error: \(error)")
        }
    }

    /**
     * Stop audio playback.
     */
    func stopAudio() {
        playerNode?.stop()
    }

    /**
     * Save audio to WAV file.
     *
     * - Parameters:
     *   - audioSamples: Audio samples as [Float]
     *   - url: Destination file URL
     */
    func saveToWav(audioSamples: [Float], to url: URL) throws {
        // Create audio format
        let audioFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: sampleRate,
            channels: 1,
            interleaved: false
        )!

        // Create audio file
        let audioFile = try AVAudioFile(
            forWriting: url,
            settings: audioFormat.settings,
            commonFormat: .pcmFormatInt16,
            interleaved: false
        )

        // Create buffer
        guard let buffer = AVAudioPCMBuffer(
            pcmFormat: audioFormat,
            frameCapacity: AVAudioFrameCount(audioSamples.count)
        ) else {
            throw TTSError.synthesisError("Failed to create buffer")
        }

        buffer.frameLength = AVAudioFrameCount(audioSamples.count)

        // Copy data
        if let channelData = buffer.floatChannelData {
            for i in 0..<audioSamples.count {
                channelData[0][i] = audioSamples[i]
            }
        }

        // Write to file
        try audioFile.write(from: buffer)
    }

    // MARK: - Utility Functions

    private func convertMLMultiArrayToFloatArray(_ array: MLMultiArray) -> [Float] {
        var result = [Float]()
        let count = array.count

        for i in 0..<count {
            result.append(Float(truncating: array[i]))
        }

        return result
    }

    // MARK: - Cleanup

    deinit {
        audioEngine?.stop()
    }
}

// MARK: - Text Normalizer

/**
 * Punjabi text normalizer (simplified version)
 * For full implementation, see scripts/preprocessing/text_normalize.py
 */
class PunjabiTextNormalizer {

    func normalize(_ text: String) -> String {
        var normalized = text

        // Unicode normalization
        normalized = normalized.precomposedStringWithCanonicalMapping

        // Remove extra whitespace
        normalized = normalized.trimmingCharacters(in: .whitespacesAndNewlines)
        normalized = normalized.replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)

        // TODO: Add number expansion, abbreviation expansion, etc.
        // For production, port the Python text_normalize.py logic

        return normalized
    }
}

// MARK: - Phoneme Converter

/**
 * Punjabi phoneme converter
 * Maps Gurmukhi text to phoneme IDs
 */
class PunjabiPhonemeConverter {

    // Phoneme to ID mapping (must match training configuration)
    private let phonemeToId: [String: Int] = [
        "PAD": 0,
        "SIL": 1,
        "SP": 2,
        // Vowels
        "ə": 3,
        "a": 4,
        "aː": 5,
        // ... add all phonemes from your config
    ]

    func textToPhonemeIds(_ text: String) throws -> [Int] {
        // TODO: Implement Gurmukhi to phoneme conversion
        // This requires a grapheme-to-phoneme (G2P) model or dictionary

        // For now, return dummy data
        // In production, you need to:
        // 1. Convert Gurmukhi characters to IPA/custom phonemes
        // 2. Map phonemes to IDs
        // 3. Add special tokens (SIL, PAD)

        return [1, 3, 4, 5, 1]  // Placeholder
    }
}

// MARK: - Usage Example

/*
// In your ViewController or SwiftUI View:

class ViewController: UIViewController {

    let ttsEngine = PunjabiTTSEngine()

    override func viewDidLoad() {
        super.viewDidLoad()

        // Initialize engine
        do {
            try ttsEngine.initialize()
        } catch {
            print("Failed to initialize TTS: \(error)")
        }
    }

    @IBAction func synthesizeButtonTapped(_ sender: UIButton) {
        let text = "ਸਤ ਸ਼੍ਰੀ ਅਕਾਲ"

        // Synthesize on background thread
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            do {
                let audio = try self?.ttsEngine.synthesize(text: text)

                DispatchQueue.main.async {
                    // Play on main thread
                    if let audioSamples = audio {
                        self?.ttsEngine.playAudio(audioSamples)
                    }
                }
            } catch {
                print("Synthesis error: \(error)")
            }
        }
    }

    @IBAction func saveButtonTapped(_ sender: UIButton) {
        let text = "ਸਤ ਸ਼੍ਰੀ ਅਕਾਲ"

        do {
            let audio = try ttsEngine.synthesize(text: text)

            // Save to documents directory
            let documentsURL = FileManager.default.urls(
                for: .documentDirectory,
                in: .userDomainMask
            )[0]
            let fileURL = documentsURL.appendingPathComponent("punjabi_tts.wav")

            try ttsEngine.saveToWav(audioSamples: audio, to: fileURL)
            print("Audio saved to: \(fileURL)")

        } catch {
            print("Error: \(error)")
        }
    }
}
*/
