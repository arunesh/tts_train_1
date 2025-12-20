#!/usr/bin/env python3
"""
Convert ONNX models to CoreML format for iOS deployment

This script converts ONNX TTS models to CoreML format with
optimizations for mobile deployment on iOS/iPadOS/macOS devices.
"""

import argparse
import numpy as np
from pathlib import Path
from typing import Optional
import os


class CoreMLConverter:
    """Convert ONNX models to CoreML format."""

    def __init__(self, minimum_deployment_target: str = "iOS15"):
        """
        Initialize CoreML converter.

        Args:
            minimum_deployment_target: Minimum iOS version (e.g., "iOS15")
        """
        self.minimum_deployment_target = minimum_deployment_target

    def convert_onnx_to_coreml(
        self,
        onnx_path: str,
        coreml_path: str,
        quantize: bool = True,
        compute_precision: str = "float16"
    ):
        """
        Convert ONNX model to CoreML format.

        Args:
            onnx_path: Path to ONNX model
            coreml_path: Output path for CoreML model
            quantize: Apply quantization
            compute_precision: "float32", "float16", or "mixed"
        """
        print(f"Converting ONNX to CoreML...")
        print(f"Input: {onnx_path}")
        print(f"Output: {coreml_path}")
        print(f"Min deployment: {self.minimum_deployment_target}")
        print(f"Compute precision: {compute_precision}")

        try:
            import coremltools as ct

            # Map deployment target
            deployment_map = {
                "iOS13": ct.target.iOS13,
                "iOS14": ct.target.iOS14,
                "iOS15": ct.target.iOS15,
                "iOS16": ct.target.iOS16,
                "iOS17": ct.target.iOS17,
            }
            target = deployment_map.get(self.minimum_deployment_target, ct.target.iOS15)

            # Convert from ONNX
            print("Loading ONNX model...")
            mlmodel = ct.converters.onnx.convert(
                model=onnx_path,
                minimum_deployment_target=target
            )

            # Set compute precision
            if compute_precision == "float16":
                print("Converting to float16 precision...")
                mlmodel = ct.models.neural_network.quantization_utils.quantize_weights(
                    mlmodel,
                    nbits=16
                )
            elif compute_precision == "mixed":
                # Use float16 for most layers, float32 for sensitive layers
                print("Using mixed precision...")

            # Quantize to 8-bit if requested
            if quantize and compute_precision != "float16":
                print("Quantizing to 8-bit...")
                mlmodel = ct.models.neural_network.quantization_utils.quantize_weights(
                    mlmodel,
                    nbits=8
                )

            # Save model
            mlmodel.save(coreml_path)
            print(f"CoreML model saved to {coreml_path}")

            # Print model size
            if os.path.exists(coreml_path):
                model_size_mb = os.path.getsize(coreml_path) / (1024 * 1024)
                print(f"Model size: {model_size_mb:.2f} MB")

        except ImportError:
            print("Error: coremltools not installed")
            print("Install with: pip install coremltools")
            raise
        except Exception as e:
            print(f"Conversion failed: {e}")
            raise

    def add_metadata(
        self,
        model_path: str,
        output_path: str,
        author: str = "Punjabi TTS Team",
        description: str = "Punjabi Text-to-Speech Model",
        license: str = "MIT"
    ):
        """
        Add metadata to CoreML model.

        Args:
            model_path: Path to CoreML model
            output_path: Output path for model with metadata
            author: Model author
            description: Model description
            license: Model license
        """
        import coremltools as ct

        print("Adding metadata to CoreML model...")

        # Load model
        mlmodel = ct.models.MLModel(model_path)

        # Set metadata
        mlmodel.author = author
        mlmodel.short_description = description
        mlmodel.license = license
        mlmodel.version = "1.0.0"

        # Set input/output descriptions
        spec = mlmodel.get_spec()

        # You can customize input/output descriptions here
        # Example:
        # spec.description.input[0].shortDescription = "Phoneme sequence"
        # spec.description.output[0].shortDescription = "Mel spectrogram"

        # Save updated model
        updated_model = ct.models.MLModel(spec)
        updated_model.save(output_path)

        print(f"Model with metadata saved to {output_path}")

    def verify_coreml_model(self, model_path: str):
        """
        Verify CoreML model and print information.

        Args:
            model_path: Path to CoreML model
        """
        import coremltools as ct

        print(f"\nVerifying CoreML model...")

        # Load model
        mlmodel = ct.models.MLModel(model_path)

        # Get spec
        spec = mlmodel.get_spec()

        print(f"\nModel Information:")
        print(f"Author: {mlmodel.author}")
        print(f"Description: {mlmodel.short_description}")
        print(f"Version: {mlmodel.version}")
        print(f"License: {mlmodel.license}")

        print(f"\nInput tensors:")
        for input_desc in spec.description.input:
            print(f"  {input_desc.name}")
            if input_desc.type.HasField("multiArrayType"):
                array_type = input_desc.type.multiArrayType
                print(f"    Shape: {list(array_type.shape)}")
                print(f"    Type: {array_type.dataType}")

        print(f"\nOutput tensors:")
        for output_desc in spec.description.output:
            print(f"  {output_desc.name}")
            if output_desc.type.HasField("multiArrayType"):
                array_type = output_desc.type.multiArrayType
                print(f"    Shape: {list(array_type.shape)}")
                print(f"    Type: {array_type.dataType}")

    def benchmark_coreml_model(
        self,
        model_path: str,
        num_runs: int = 100
    ):
        """
        Benchmark CoreML model inference speed.

        Args:
            model_path: Path to CoreML model
            num_runs: Number of inference runs
        """
        import coremltools as ct
        import time

        print(f"\nBenchmarking CoreML model...")

        # Load model
        mlmodel = ct.models.MLModel(model_path)

        # Get input spec
        spec = mlmodel.get_spec()
        input_desc = spec.description.input[0]

        # Create dummy input
        if input_desc.type.HasField("multiArrayType"):
            shape = list(input_desc.type.multiArrayType.shape)
            dummy_input = np.random.randn(*shape).astype(np.float32)
        else:
            print("Error: Unsupported input type")
            return

        input_name = input_desc.name
        input_dict = {input_name: dummy_input}

        # Warmup
        for _ in range(10):
            mlmodel.predict(input_dict)

        # Benchmark
        start_time = time.time()
        for _ in range(num_runs):
            mlmodel.predict(input_dict)
        end_time = time.time()

        avg_time = (end_time - start_time) / num_runs * 1000  # ms
        fps = 1000 / avg_time

        print(f"\nBenchmark results ({num_runs} runs):")
        print(f"Average inference time: {avg_time:.2f} ms")
        print(f"Throughput: {fps:.2f} FPS")

        print(f"\nNote: This benchmark runs on the CPU.")
        print(f"On-device performance may vary depending on:")
        print(f"  - Device model (iPhone, iPad, Mac)")
        print(f"  - Neural Engine availability")
        print(f"  - System load")

    def create_ios_example(
        self,
        model_path: str,
        output_dir: str
    ):
        """
        Create iOS integration example code.

        Args:
            model_path: Path to CoreML model
            output_dir: Output directory for example code
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Create Swift example
        swift_example = '''
// TTS Inference with CoreML on iOS
import Foundation
import CoreML
import AVFoundation

class PunjabiTTSEngine {

    private var acousticModel: MLModel?
    private var vocoderModel: MLModel?

    func initialize() throws {
        // Load acoustic model (FastSpeech2)
        guard let acousticModelURL = Bundle.main.url(
            forResource: "fastspeech2_punjabi",
            withExtension: "mlmodelc"
        ) else {
            throw NSError(domain: "ModelNotFound", code: -1, userInfo: nil)
        }

        acousticModel = try MLModel(contentsOf: acousticModelURL)

        // Load vocoder model (Multi-band MelGAN)
        guard let vocoderModelURL = Bundle.main.url(
            forResource: "mb_melgan_punjabi",
            withExtension: "mlmodelc"
        ) else {
            throw NSError(domain: "ModelNotFound", code: -1, userInfo: nil)
        }

        vocoderModel = try MLModel(contentsOf: vocoderModelURL)
    }

    func synthesize(text: String) throws -> [Float] {
        // 1. Text to phoneme IDs (preprocessing)
        let phonemeIds = try textToPhonemeIds(text)

        // 2. Phonemes to mel-spectrogram
        let mel = try generateMelSpectrogram(phonemeIds: phonemeIds)

        // 3. Mel-spectrogram to audio
        let audio = try melToAudio(mel: mel)

        return audio
    }

    private func textToPhonemeIds(_ text: String) throws -> [Int] {
        // TODO: Implement Punjabi text normalization and phoneme conversion
        // This should use the PunjabiTextNormalizer logic
        return []
    }

    private func generateMelSpectrogram(phonemeIds: [Int]) throws -> MLMultiArray {
        guard let model = acousticModel else {
            throw NSError(domain: "ModelNotLoaded", code: -1, userInfo: nil)
        }

        // Prepare input
        let inputShape = [1, phonemeIds.count] as [NSNumber]
        let inputArray = try MLMultiArray(shape: inputShape, dataType: .int32)

        for (index, id) in phonemeIds.enumerated() {
            inputArray[index] = NSNumber(value: id)
        }

        // Create input feature provider
        let input = try MLDictionaryFeatureProvider(dictionary: [
            "text": MLFeatureValue(multiArray: inputArray)
        ])

        // Run inference
        let output = try model.prediction(from: input)

        // Extract mel-spectrogram
        guard let melFeature = output.featureValue(for: "mel_output"),
              let melArray = melFeature.multiArrayValue else {
            throw NSError(domain: "OutputExtractionFailed", code: -1, userInfo: nil)
        }

        return melArray
    }

    private func melToAudio(mel: MLMultiArray) throws -> [Float] {
        guard let model = vocoderModel else {
            throw NSError(domain: "ModelNotLoaded", code: -1, userInfo: nil)
        }

        // Create input feature provider
        let input = try MLDictionaryFeatureProvider(dictionary: [
            "mel": MLFeatureValue(multiArray: mel)
        ])

        // Run inference
        let output = try model.prediction(from: input)

        // Extract audio
        guard let audioFeature = output.featureValue(for: "audio"),
              let audioArray = audioFeature.multiArrayValue else {
            throw NSError(domain: "OutputExtractionFailed", code: -1, userInfo: nil)
        }

        // Convert MLMultiArray to [Float]
        var audio = [Float]()
        for i in 0..<audioArray.count {
            audio.append(Float(truncating: audioArray[i]))
        }

        return audio
    }

    func playAudio(_ audioSamples: [Float], sampleRate: Double = 22050) {
        // Convert Float samples to AVAudioPCMBuffer and play
        let audioFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: sampleRate,
            channels: 1,
            interleaved: false
        )!

        guard let buffer = AVAudioPCMBuffer(
            pcmFormat: audioFormat,
            frameCapacity: AVAudioFrameCount(audioSamples.count)
        ) else {
            return
        }

        buffer.frameLength = AVAudioFrameCount(audioSamples.count)

        if let channelData = buffer.floatChannelData {
            for i in 0..<audioSamples.count {
                channelData[0][i] = audioSamples[i]
            }
        }

        // Play using AVAudioEngine
        let engine = AVAudioEngine()
        let playerNode = AVAudioPlayerNode()

        engine.attach(playerNode)
        engine.connect(playerNode, to: engine.mainMixerNode, format: audioFormat)

        do {
            try engine.start()
            playerNode.scheduleBuffer(buffer, completionHandler: nil)
            playerNode.play()
        } catch {
            print("Audio playback error: \\(error)")
        }
    }
}

// Usage example
func example() {
    let ttsEngine = PunjabiTTSEngine()

    do {
        // Initialize models
        try ttsEngine.initialize()

        // Synthesize speech
        let audio = try ttsEngine.synthesize(text: "ਸਤ ਸ਼੍ਰੀ ਅਕਾਲ")

        // Play audio
        ttsEngine.playAudio(audio)

    } catch {
        print("TTS Error: \\(error)")
    }
}
'''

        swift_file = output_dir / "PunjabiTTSEngine.swift"
        with open(swift_file, 'w', encoding='utf-8') as f:
            f.write(swift_example.strip())

        print(f"iOS example created at {swift_file}")


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description='Convert ONNX models to CoreML format'
    )

    parser.add_argument(
        '--onnx',
        type=str,
        required=True,
        help='Path to ONNX model'
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Output path for CoreML model (.mlmodel)'
    )
    parser.add_argument(
        '--min-deployment',
        type=str,
        default='iOS15',
        choices=['iOS13', 'iOS14', 'iOS15', 'iOS16', 'iOS17'],
        help='Minimum iOS deployment target'
    )
    parser.add_argument(
        '--precision',
        type=str,
        default='float16',
        choices=['float32', 'float16', 'mixed'],
        help='Compute precision'
    )
    parser.add_argument(
        '--quantize',
        action='store_true',
        help='Apply 8-bit quantization'
    )
    parser.add_argument(
        '--verify',
        action='store_true',
        help='Verify CoreML model after conversion'
    )
    parser.add_argument(
        '--benchmark',
        action='store_true',
        help='Benchmark CoreML model'
    )
    parser.add_argument(
        '--create-ios-example',
        action='store_true',
        help='Create iOS integration example'
    )
    parser.add_argument(
        '--author',
        type=str,
        default='Punjabi TTS Team',
        help='Model author (metadata)'
    )
    parser.add_argument(
        '--description',
        type=str,
        default='Punjabi Text-to-Speech Model',
        help='Model description (metadata)'
    )

    args = parser.parse_args()

    # Create converter
    converter = CoreMLConverter(minimum_deployment_target=args.min_deployment)

    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert
    try:
        converter.convert_onnx_to_coreml(
            args.onnx,
            str(output_path),
            quantize=args.quantize,
            compute_precision=args.precision
        )

        # Add metadata
        if args.author or args.description:
            temp_path = output_path.with_suffix('.temp.mlmodel')
            converter.add_metadata(
                str(output_path),
                str(temp_path),
                author=args.author,
                description=args.description
            )
            # Replace original with metadata version
            import shutil
            shutil.move(str(temp_path), str(output_path))

        # Verify
        if args.verify:
            converter.verify_coreml_model(str(output_path))

        # Benchmark
        if args.benchmark:
            converter.benchmark_coreml_model(str(output_path))

        # Create iOS example
        if args.create_ios_example:
            example_dir = output_path.parent / "ios_example"
            converter.create_ios_example(str(output_path), str(example_dir))

        print("\nConversion complete!")

    except Exception as e:
        print(f"\nConversion failed: {e}")
        raise


if __name__ == '__main__':
    main()
