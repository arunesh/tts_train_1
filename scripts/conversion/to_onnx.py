#!/usr/bin/env python3
"""
Convert PyTorch TTS models to ONNX format

This script converts trained FastSpeech2 and vocoder models to ONNX format
for cross-platform deployment and optimization.
"""

import argparse
import torch
import torch.onnx
import onnx
import onnxruntime as ort
from pathlib import Path
import yaml
import numpy as np
from typing import Dict, Tuple, Optional


class ONNXConverter:
    """Convert PyTorch TTS models to ONNX format."""

    def __init__(self, opset_version: int = 15):
        """
        Initialize ONNX converter.

        Args:
            opset_version: ONNX opset version (default: 15)
        """
        self.opset_version = opset_version

    def convert_fastspeech2(
        self,
        model: torch.nn.Module,
        output_path: str,
        max_text_length: int = 200,
        dynamic_axes: bool = True
    ):
        """
        Convert FastSpeech2 model to ONNX.

        Args:
            model: PyTorch FastSpeech2 model
            output_path: Path to save ONNX model
            max_text_length: Maximum text sequence length
            dynamic_axes: Use dynamic axes for variable-length input
        """
        model.eval()

        # Create dummy inputs
        dummy_text = torch.randint(0, 100, (1, max_text_length), dtype=torch.long)
        dummy_text_length = torch.tensor([max_text_length], dtype=torch.long)

        dummy_input = {
            'text': dummy_text,
            'text_length': dummy_text_length
        }

        # Define input names
        input_names = ['text', 'text_length']

        # Define output names
        output_names = ['mel_output', 'mel_postnet_output', 'duration', 'pitch', 'energy']

        # Define dynamic axes
        if dynamic_axes:
            dynamic_axes_dict = {
                'text': {1: 'text_seq_len'},
                'mel_output': {1: 'mel_seq_len'},
                'mel_postnet_output': {1: 'mel_seq_len'},
                'duration': {1: 'text_seq_len'},
                'pitch': {1: 'text_seq_len'},
                'energy': {1: 'text_seq_len'}
            }
        else:
            dynamic_axes_dict = None

        print("Converting FastSpeech2 model to ONNX...")
        print(f"Opset version: {self.opset_version}")
        print(f"Dynamic axes: {dynamic_axes}")

        # Export to ONNX
        with torch.no_grad():
            torch.onnx.export(
                model,
                (dummy_input,),
                output_path,
                export_params=True,
                opset_version=self.opset_version,
                do_constant_folding=True,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes_dict,
                verbose=False
            )

        print(f"Model exported to {output_path}")

        # Verify ONNX model
        self.verify_onnx_model(output_path)

    def convert_vocoder(
        self,
        model: torch.nn.Module,
        output_path: str,
        mel_length: int = 100,
        n_mels: int = 80,
        dynamic_axes: bool = True
    ):
        """
        Convert vocoder model to ONNX.

        Args:
            model: PyTorch vocoder model (e.g., Multi-band MelGAN)
            output_path: Path to save ONNX model
            mel_length: Length of mel spectrogram sequence
            n_mels: Number of mel bins
            dynamic_axes: Use dynamic axes for variable-length input
        """
        model.eval()

        # Create dummy input (mel spectrogram)
        dummy_mel = torch.randn(1, n_mels, mel_length, dtype=torch.float32)

        # Define input/output names
        input_names = ['mel']
        output_names = ['audio']

        # Define dynamic axes
        if dynamic_axes:
            dynamic_axes_dict = {
                'mel': {2: 'mel_frames'},
                'audio': {1: 'audio_samples'}
            }
        else:
            dynamic_axes_dict = None

        print("Converting vocoder model to ONNX...")
        print(f"Opset version: {self.opset_version}")
        print(f"Dynamic axes: {dynamic_axes}")

        # Export to ONNX
        with torch.no_grad():
            torch.onnx.export(
                model,
                dummy_mel,
                output_path,
                export_params=True,
                opset_version=self.opset_version,
                do_constant_folding=True,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes_dict,
                verbose=False
            )

        print(f"Model exported to {output_path}")

        # Verify ONNX model
        self.verify_onnx_model(output_path)

    def verify_onnx_model(self, model_path: str) -> bool:
        """
        Verify ONNX model validity.

        Args:
            model_path: Path to ONNX model

        Returns:
            True if valid, False otherwise
        """
        try:
            # Load and check model
            onnx_model = onnx.load(model_path)
            onnx.checker.check_model(onnx_model)

            print("ONNX model is valid!")

            # Print model info
            print(f"\nModel Information:")
            print(f"IR version: {onnx_model.ir_version}")
            print(f"Producer: {onnx_model.producer_name} {onnx_model.producer_version}")
            print(f"Opset version: {onnx_model.opset_import[0].version}")

            print(f"\nInputs:")
            for input_tensor in onnx_model.graph.input:
                print(f"  {input_tensor.name}: {self._get_tensor_shape(input_tensor)}")

            print(f"\nOutputs:")
            for output_tensor in onnx_model.graph.output:
                print(f"  {output_tensor.name}: {self._get_tensor_shape(output_tensor)}")

            return True

        except Exception as e:
            print(f"ONNX model verification failed: {e}")
            return False

    def _get_tensor_shape(self, tensor) -> str:
        """Get tensor shape as string."""
        shape = []
        for dim in tensor.type.tensor_type.shape.dim:
            if dim.dim_value:
                shape.append(str(dim.dim_value))
            elif dim.dim_param:
                shape.append(dim.dim_param)
            else:
                shape.append('?')
        return f"[{', '.join(shape)}]"

    def optimize_onnx_model(
        self,
        input_path: str,
        output_path: str,
        optimization_level: str = "basic"
    ):
        """
        Optimize ONNX model.

        Args:
            input_path: Path to input ONNX model
            output_path: Path to save optimized model
            optimization_level: "basic", "extended", or "all"
        """
        print(f"Optimizing ONNX model...")
        print(f"Optimization level: {optimization_level}")

        # Load model
        model = onnx.load(input_path)

        # Optimize
        from onnxruntime.transformers import optimizer
        from onnxruntime.transformers.fusion_options import FusionOptions

        # Set optimization options
        optimization_options = FusionOptions('bert')  # Use BERT-like optimizations
        optimization_options.enable_gelu = True
        optimization_options.enable_layer_norm = True
        optimization_options.enable_attention = True
        optimization_options.enable_skip_layer_norm = True
        optimization_options.enable_bias_skip_layer_norm = True

        # Optimize
        optimized_model = optimizer.optimize_model(
            input_path,
            model_type='bert',
            num_heads=2,
            hidden_size=256,
            optimization_options=optimization_options
        )

        # Save
        optimized_model.save_model_to_file(output_path)
        print(f"Optimized model saved to {output_path}")

    def quantize_onnx_model(
        self,
        input_path: str,
        output_path: str,
        quantization_type: str = "dynamic"
    ):
        """
        Quantize ONNX model to reduce size and improve inference speed.

        Args:
            input_path: Path to input ONNX model
            output_path: Path to save quantized model
            quantization_type: "dynamic" or "static"
        """
        from onnxruntime.quantization import quantize_dynamic, QuantType

        print(f"Quantizing ONNX model...")
        print(f"Quantization type: {quantization_type}")

        if quantization_type == "dynamic":
            quantize_dynamic(
                input_path,
                output_path,
                weight_type=QuantType.QUInt8
            )
        else:
            raise NotImplementedError("Static quantization not yet implemented")

        print(f"Quantized model saved to {output_path}")

        # Compare file sizes
        import os
        original_size = os.path.getsize(input_path) / (1024 * 1024)  # MB
        quantized_size = os.path.getsize(output_path) / (1024 * 1024)  # MB

        print(f"\nModel size comparison:")
        print(f"Original: {original_size:.2f} MB")
        print(f"Quantized: {quantized_size:.2f} MB")
        print(f"Reduction: {(1 - quantized_size/original_size) * 100:.1f}%")

    def benchmark_onnx_model(
        self,
        model_path: str,
        num_runs: int = 100
    ):
        """
        Benchmark ONNX model inference speed.

        Args:
            model_path: Path to ONNX model
            num_runs: Number of inference runs for benchmarking
        """
        import time

        print(f"Benchmarking ONNX model...")

        # Create ONNX Runtime session
        session = ort.InferenceSession(
            model_path,
            providers=['CPUExecutionProvider']
        )

        # Get input shape
        input_info = session.get_inputs()[0]
        input_shape = input_info.shape

        # Create dummy input
        # Replace dynamic dimensions with fixed values
        fixed_shape = []
        for dim in input_shape:
            if isinstance(dim, str):
                fixed_shape.append(50)  # Use 50 for dynamic dimensions
            else:
                fixed_shape.append(dim)

        dummy_input = np.random.randn(*fixed_shape).astype(np.float32)

        # Warmup
        for _ in range(10):
            session.run(None, {input_info.name: dummy_input})

        # Benchmark
        start_time = time.time()
        for _ in range(num_runs):
            session.run(None, {input_info.name: dummy_input})
        end_time = time.time()

        avg_time = (end_time - start_time) / num_runs * 1000  # ms
        fps = 1000 / avg_time

        print(f"\nBenchmark results ({num_runs} runs):")
        print(f"Average inference time: {avg_time:.2f} ms")
        print(f"Throughput: {fps:.2f} FPS")


def load_pytorch_model(checkpoint_path: str, config_path: Optional[str] = None):
    """
    Load PyTorch model from checkpoint.

    Args:
        checkpoint_path: Path to model checkpoint
        config_path: Path to model configuration (optional)

    Returns:
        Loaded PyTorch model
    """
    print(f"Loading PyTorch model from {checkpoint_path}")

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # Extract model state dict
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    # TODO: Initialize model architecture from config
    # This is a placeholder - you need to implement model initialization
    # based on your specific model architecture

    print("Warning: Model architecture initialization not implemented")
    print("You need to implement model initialization based on your config")

    return None  # Placeholder


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description='Convert PyTorch TTS models to ONNX format'
    )

    parser.add_argument(
        '--model-type',
        type=str,
        required=True,
        choices=['fastspeech2', 'vocoder'],
        help='Type of model to convert'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to PyTorch checkpoint'
    )
    parser.add_argument(
        '--config',
        type=str,
        help='Path to model configuration file'
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Output path for ONNX model'
    )
    parser.add_argument(
        '--opset-version',
        type=int,
        default=15,
        help='ONNX opset version (default: 15)'
    )
    parser.add_argument(
        '--optimize',
        action='store_true',
        help='Optimize ONNX model'
    )
    parser.add_argument(
        '--quantize',
        action='store_true',
        help='Quantize ONNX model to INT8'
    )
    parser.add_argument(
        '--benchmark',
        action='store_true',
        help='Benchmark ONNX model inference'
    )
    parser.add_argument(
        '--no-dynamic-axes',
        action='store_true',
        help='Disable dynamic axes (use fixed input shapes)'
    )

    args = parser.parse_args()

    # Create converter
    converter = ONNXConverter(opset_version=args.opset_version)

    # Load PyTorch model
    model = load_pytorch_model(args.checkpoint, args.config)

    if model is None:
        print("\nError: Model initialization not implemented")
        print("This script provides the conversion framework.")
        print("You need to implement model loading for your specific architecture.")
        print("\nPlease:")
        print("1. Implement load_pytorch_model() function")
        print("2. Initialize your model architecture")
        print("3. Load weights from checkpoint")
        return

    # Convert to ONNX
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.model_type == 'fastspeech2':
        converter.convert_fastspeech2(
            model,
            str(output_path),
            dynamic_axes=not args.no_dynamic_axes
        )
    else:  # vocoder
        converter.convert_vocoder(
            model,
            str(output_path),
            dynamic_axes=not args.no_dynamic_axes
        )

    # Optimize if requested
    if args.optimize:
        optimized_path = output_path.with_suffix('.optimized.onnx')
        converter.optimize_onnx_model(
            str(output_path),
            str(optimized_path)
        )
        output_path = optimized_path

    # Quantize if requested
    if args.quantize:
        quantized_path = output_path.with_suffix('.quantized.onnx')
        converter.quantize_onnx_model(
            str(output_path),
            str(quantized_path)
        )
        output_path = quantized_path

    # Benchmark if requested
    if args.benchmark:
        converter.benchmark_onnx_model(str(output_path))

    print("\nConversion complete!")


if __name__ == '__main__':
    main()
