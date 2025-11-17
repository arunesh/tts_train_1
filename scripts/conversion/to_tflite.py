#!/usr/bin/env python3
"""
Convert ONNX models to TensorFlow Lite format for Android deployment

This script converts ONNX TTS models to TensorFlow Lite format with
optimizations for mobile deployment on Android devices.
"""

import argparse
import numpy as np
from pathlib import Path
from typing import Optional
import os


class TFLiteConverter:
    """Convert ONNX models to TensorFlow Lite format."""

    def __init__(self):
        """Initialize TFLite converter."""
        self.temp_dir = Path("temp_tf_models")
        self.temp_dir.mkdir(exist_ok=True)

    def onnx_to_tensorflow(
        self,
        onnx_path: str,
        tf_output_dir: str
    ) -> str:
        """
        Convert ONNX model to TensorFlow SavedModel format.

        Args:
            onnx_path: Path to ONNX model
            tf_output_dir: Output directory for TensorFlow model

        Returns:
            Path to TensorFlow SavedModel directory
        """
        print(f"Converting ONNX to TensorFlow...")
        print(f"Input: {onnx_path}")
        print(f"Output: {tf_output_dir}")

        try:
            import onnx
            from onnx_tf.backend import prepare

            # Load ONNX model
            onnx_model = onnx.load(onnx_path)

            # Convert to TensorFlow
            tf_rep = prepare(onnx_model)

            # Export as SavedModel
            tf_rep.export_graph(tf_output_dir)

            print(f"TensorFlow model saved to {tf_output_dir}")
            return tf_output_dir

        except ImportError as e:
            print(f"Error: Required package not installed")
            print("Install with: pip install onnx-tf")
            raise

    def tensorflow_to_tflite(
        self,
        tf_model_path: str,
        tflite_output_path: str,
        optimization_level: str = "default",
        quantization_type: Optional[str] = None
    ):
        """
        Convert TensorFlow SavedModel to TensorFlow Lite.

        Args:
            tf_model_path: Path to TensorFlow SavedModel directory
            tflite_output_path: Output path for TFLite model
            optimization_level: "none", "default", or "optimize_for_size"
            quantization_type: None, "float16", "int8", or "dynamic"
        """
        import tensorflow as tf

        print(f"Converting TensorFlow to TFLite...")
        print(f"Optimization level: {optimization_level}")
        print(f"Quantization type: {quantization_type}")

        # Create converter
        converter = tf.lite.TFLiteConverter.from_saved_model(tf_model_path)

        # Set optimization options
        if optimization_level == "default":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        elif optimization_level == "optimize_for_size":
            converter.optimizations = [tf.lite.Optimize.OPTIMIZE_FOR_SIZE]

        # Set quantization
        if quantization_type == "float16":
            converter.target_spec.supported_types = [tf.float16]
        elif quantization_type == "int8":
            # Full integer quantization
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.uint8
            converter.inference_output_type = tf.uint8

            # Note: For full INT8 quantization, you need to provide
            # a representative dataset. This is a placeholder.
            # def representative_dataset():
            #     for _ in range(100):
            #         data = np.random.rand(1, 80, 100).astype(np.float32)
            #         yield [data]
            # converter.representative_dataset = representative_dataset

        elif quantization_type == "dynamic":
            # Dynamic range quantization
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

        # Convert
        try:
            tflite_model = converter.convert()

            # Save model
            with open(tflite_output_path, 'wb') as f:
                f.write(tflite_model)

            print(f"TFLite model saved to {tflite_output_path}")

            # Print model size
            model_size_mb = os.path.getsize(tflite_output_path) / (1024 * 1024)
            print(f"Model size: {model_size_mb:.2f} MB")

        except Exception as e:
            print(f"Conversion failed: {e}")
            raise

    def convert_onnx_to_tflite(
        self,
        onnx_path: str,
        tflite_path: str,
        optimization_level: str = "default",
        quantization_type: Optional[str] = None,
        cleanup: bool = True
    ):
        """
        Convert ONNX model directly to TFLite (two-step process).

        Args:
            onnx_path: Path to ONNX model
            tflite_path: Output path for TFLite model
            optimization_level: Optimization level
            quantization_type: Quantization type
            cleanup: Remove intermediate TensorFlow model
        """
        # Step 1: ONNX to TensorFlow
        tf_dir = self.temp_dir / Path(onnx_path).stem / "tf_model"
        tf_model_path = self.onnx_to_tensorflow(onnx_path, str(tf_dir))

        # Step 2: TensorFlow to TFLite
        self.tensorflow_to_tflite(
            tf_model_path,
            tflite_path,
            optimization_level,
            quantization_type
        )

        # Cleanup
        if cleanup:
            import shutil
            shutil.rmtree(tf_dir, ignore_errors=True)
            print("Cleaned up intermediate files")

    def verify_tflite_model(self, model_path: str):
        """
        Verify TFLite model and print information.

        Args:
            model_path: Path to TFLite model
        """
        import tensorflow as tf

        print(f"\nVerifying TFLite model...")

        # Load model
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()

        # Get input/output details
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        print(f"\nModel Information:")
        print(f"Number of inputs: {len(input_details)}")
        print(f"Number of outputs: {len(output_details)}")

        print(f"\nInput tensors:")
        for i, details in enumerate(input_details):
            print(f"  [{i}] {details['name']}")
            print(f"      Shape: {details['shape']}")
            print(f"      Type: {details['dtype']}")

        print(f"\nOutput tensors:")
        for i, details in enumerate(output_details):
            print(f"  [{i}] {details['name']}")
            print(f"      Shape: {details['shape']}")
            print(f"      Type: {details['dtype']}")

    def benchmark_tflite_model(
        self,
        model_path: str,
        num_runs: int = 100
    ):
        """
        Benchmark TFLite model inference speed.

        Args:
            model_path: Path to TFLite model
            num_runs: Number of inference runs
        """
        import tensorflow as tf
        import time

        print(f"\nBenchmarking TFLite model...")

        # Load model
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()

        # Get input details
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Create dummy input
        input_shape = input_details[0]['shape']
        input_dtype = input_details[0]['dtype']
        dummy_input = np.random.randn(*input_shape).astype(input_dtype)

        # Warmup
        for _ in range(10):
            interpreter.set_tensor(input_details[0]['index'], dummy_input)
            interpreter.invoke()

        # Benchmark
        start_time = time.time()
        for _ in range(num_runs):
            interpreter.set_tensor(input_details[0]['index'], dummy_input)
            interpreter.invoke()
        end_time = time.time()

        avg_time = (end_time - start_time) / num_runs * 1000  # ms
        fps = 1000 / avg_time

        print(f"\nBenchmark results ({num_runs} runs):")
        print(f"Average inference time: {avg_time:.2f} ms")
        print(f"Throughput: {fps:.2f} FPS")

        # Estimate on-device performance
        # Mobile devices are typically 2-5x slower than desktop CPU
        mobile_estimate_low = avg_time * 2
        mobile_estimate_high = avg_time * 5

        print(f"\nEstimated mobile performance:")
        print(f"Best case: {mobile_estimate_low:.2f} ms")
        print(f"Worst case: {mobile_estimate_high:.2f} ms")

    def create_android_example(
        self,
        model_path: str,
        output_dir: str
    ):
        """
        Create Android integration example code.

        Args:
            model_path: Path to TFLite model
            output_dir: Output directory for example code
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Create Kotlin example
        kotlin_example = '''
// TTS Inference with TensorFlow Lite on Android
package com.example.punjabi_tts

import android.content.Context
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.io.FileInputStream
import java.nio.channels.FileChannel

class PunjabiTTSEngine(private val context: Context) {

    private var acousticInterpreter: Interpreter? = null
    private var vocoderInterpreter: Interpreter? = null

    fun initialize(
        acousticModelPath: String,
        vocoderModelPath: String
    ) {
        // Load acoustic model (FastSpeech2)
        acousticInterpreter = Interpreter(loadModelFile(acousticModelPath))

        // Load vocoder model (Multi-band MelGAN)
        vocoderInterpreter = Interpreter(loadModelFile(vocoderModelPath))
    }

    private fun loadModelFile(modelPath: String): ByteBuffer {
        val assetFileDescriptor = context.assets.openFd(modelPath)
        val fileInputStream = FileInputStream(assetFileDescriptor.fileDescriptor)
        val fileChannel = fileInputStream.channel
        val startOffset = assetFileDescriptor.startOffset
        val declaredLength = assetFileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }

    fun synthesize(text: String): FloatArray {
        // 1. Text to phoneme IDs (preprocessing)
        val phonemeIds = textToPhonemeIds(text)

        // 2. Phonemes to mel-spectrogram
        val mel = generateMelSpectrogram(phonemeIds)

        // 3. Mel-spectrogram to audio
        val audio = melToAudio(mel)

        return audio
    }

    private fun textToPhonemeIds(text: String): IntArray {
        // TODO: Implement Punjabi text normalization and phoneme conversion
        // This should use the PunjabiTextNormalizer logic
        return intArrayOf()
    }

    private fun generateMelSpectrogram(phonemeIds: IntArray): Array<FloatArray> {
        // Prepare input
        val inputBuffer = ByteBuffer.allocateDirect(phonemeIds.size * 4)
        inputBuffer.order(ByteOrder.nativeOrder())
        phonemeIds.forEach { inputBuffer.putInt(it) }

        // Prepare output
        // Shape: [1, n_mels, mel_length]
        val melOutput = Array(1) { Array(80) { FloatArray(200) } }

        // Run inference
        acousticInterpreter?.run(inputBuffer, melOutput)

        return melOutput[0]
    }

    private fun melToAudio(mel: Array<FloatArray>): FloatArray {
        // Prepare input
        val nMels = mel.size
        val melLength = mel[0].size

        val inputBuffer = ByteBuffer.allocateDirect(nMels * melLength * 4)
        inputBuffer.order(ByteOrder.nativeOrder())

        for (i in 0 until nMels) {
            for (j in 0 until melLength) {
                inputBuffer.putFloat(mel[i][j])
            }
        }

        // Prepare output
        val audioLength = melLength * 256  // hop_length = 256
        val audioOutput = FloatArray(audioLength)

        // Run inference
        vocoderInterpreter?.run(inputBuffer, audioOutput)

        return audioOutput
    }

    fun close() {
        acousticInterpreter?.close()
        vocoderInterpreter?.close()
    }
}

// Usage example
fun example() {
    val ttsEngine = PunjabiTTSEngine(context)

    // Initialize models
    ttsEngine.initialize(
        acousticModelPath = "fastspeech2_punjabi.tflite",
        vocoderModelPath = "mb_melgan_punjabi.tflite"
    )

    // Synthesize speech
    val audio = ttsEngine.synthesize("ਸਤ ਸ਼੍ਰੀ ਅਕਾਲ")

    // Play audio...

    // Cleanup
    ttsEngine.close()
}
'''

        kotlin_file = output_dir / "PunjabiTTSEngine.kt"
        with open(kotlin_file, 'w', encoding='utf-8') as f:
            f.write(kotlin_example.strip())

        print(f"Android example created at {kotlin_file}")


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description='Convert ONNX models to TensorFlow Lite'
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
        help='Output path for TFLite model'
    )
    parser.add_argument(
        '--optimization',
        type=str,
        default='default',
        choices=['none', 'default', 'optimize_for_size'],
        help='Optimization level'
    )
    parser.add_argument(
        '--quantization',
        type=str,
        choices=['float16', 'int8', 'dynamic'],
        help='Quantization type'
    )
    parser.add_argument(
        '--verify',
        action='store_true',
        help='Verify TFLite model after conversion'
    )
    parser.add_argument(
        '--benchmark',
        action='store_true',
        help='Benchmark TFLite model'
    )
    parser.add_argument(
        '--create-android-example',
        action='store_true',
        help='Create Android integration example'
    )
    parser.add_argument(
        '--no-cleanup',
        action='store_true',
        help='Keep intermediate TensorFlow model'
    )

    args = parser.parse_args()

    # Create converter
    converter = TFLiteConverter()

    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert
    try:
        converter.convert_onnx_to_tflite(
            args.onnx,
            str(output_path),
            args.optimization,
            args.quantization,
            cleanup=not args.no_cleanup
        )

        # Verify
        if args.verify:
            converter.verify_tflite_model(str(output_path))

        # Benchmark
        if args.benchmark:
            converter.benchmark_tflite_model(str(output_path))

        # Create Android example
        if args.create_android_example:
            example_dir = output_path.parent / "android_example"
            converter.create_android_example(str(output_path), str(example_dir))

        print("\nConversion complete!")

    except Exception as e:
        print(f"\nConversion failed: {e}")
        raise


if __name__ == '__main__':
    main()
