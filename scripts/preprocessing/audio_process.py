#!/usr/bin/env python3
"""
Audio Processing for TTS Training

This script processes raw audio files for TTS training:
- Converts to target sample rate (22050 Hz)
- Converts to mono
- Normalizes audio levels
- Removes silence
- Splits long audio into utterances
- Quality filtering (SNR, clipping detection)
- Creates metadata file
"""

import argparse
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from typing import Tuple, List, Optional
import pandas as pd
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class AudioProcessor:
    """Process audio files for TTS training."""

    def __init__(
        self,
        target_sr: int = 22050,
        target_db: float = -23.0,
        silence_threshold_db: float = -40.0,
        min_silence_duration: float = 0.3,
        max_utterance_length: float = 15.0,
        min_utterance_length: float = 1.0,
        min_snr_db: float = 20.0
    ):
        """
        Initialize audio processor.

        Args:
            target_sr: Target sample rate (default: 22050 Hz)
            target_db: Target loudness in LUFS/dB (default: -23.0)
            silence_threshold_db: Threshold for silence detection (default: -40 dB)
            min_silence_duration: Minimum silence duration in seconds (default: 0.3s)
            max_utterance_length: Maximum utterance length in seconds (default: 15s)
            min_utterance_length: Minimum utterance length in seconds (default: 1s)
            min_snr_db: Minimum acceptable SNR in dB (default: 20 dB)
        """
        self.target_sr = target_sr
        self.target_db = target_db
        self.silence_threshold_db = silence_threshold_db
        self.min_silence_duration = min_silence_duration
        self.max_utterance_length = max_utterance_length
        self.min_utterance_length = min_utterance_length
        self.min_snr_db = min_snr_db

    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file and convert to mono.

        Args:
            audio_path: Path to audio file

        Returns:
            Tuple of (audio_array, sample_rate)
        """
        audio, sr = librosa.load(audio_path, sr=None, mono=True)
        return audio, sr

    def resample(self, audio: np.ndarray, orig_sr: int) -> np.ndarray:
        """
        Resample audio to target sample rate.

        Args:
            audio: Audio array
            orig_sr: Original sample rate

        Returns:
            Resampled audio array
        """
        if orig_sr != self.target_sr:
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=self.target_sr)
        return audio

    def normalize_loudness(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize audio to target loudness level.

        Args:
            audio: Input audio array

        Returns:
            Normalized audio array
        """
        # Calculate RMS
        rms = np.sqrt(np.mean(audio ** 2))

        # Avoid division by zero
        if rms < 1e-10:
            return audio

        # Calculate current dB level
        current_db = 20 * np.log10(rms)

        # Calculate gain needed
        gain_db = self.target_db - current_db
        gain_linear = 10 ** (gain_db / 20)

        # Apply gain
        normalized = audio * gain_linear

        # Prevent clipping
        max_val = np.abs(normalized).max()
        if max_val > 0.99:
            normalized = normalized * (0.99 / max_val)

        return normalized

    def remove_silence(
        self,
        audio: np.ndarray,
        return_intervals: bool = False
    ) -> Tuple[np.ndarray, Optional[List[Tuple[int, int]]]]:
        """
        Remove leading and trailing silence from audio.

        Args:
            audio: Input audio array
            return_intervals: Whether to return non-silent intervals

        Returns:
            Trimmed audio and optionally list of (start, end) sample indices
        """
        # Convert dB to amplitude
        threshold_amp = 10 ** (self.silence_threshold_db / 20)

        # Get intervals of non-silence
        intervals = librosa.effects.split(
            audio,
            top_db=-self.silence_threshold_db,
            frame_length=2048,
            hop_length=512
        )

        if len(intervals) == 0:
            # All silence
            if return_intervals:
                return np.array([]), []
            return np.array([])

        # Trim to first and last non-silent regions
        start = intervals[0][0]
        end = intervals[-1][1]

        trimmed = audio[start:end]

        if return_intervals:
            # Adjust intervals relative to trimmed audio
            adjusted_intervals = [(s - start, e - start) for s, e in intervals]
            return trimmed, adjusted_intervals

        return trimmed

    def detect_clipping(self, audio: np.ndarray) -> float:
        """
        Detect clipping in audio.

        Args:
            audio: Audio array

        Returns:
            Percentage of clipped samples
        """
        clipping_threshold = 0.99
        clipped_samples = np.sum(np.abs(audio) >= clipping_threshold)
        clipping_percentage = (clipped_samples / len(audio)) * 100
        return clipping_percentage

    def estimate_snr(self, audio: np.ndarray) -> float:
        """
        Estimate Signal-to-Noise Ratio (simple method).

        Args:
            audio: Audio array

        Returns:
            Estimated SNR in dB
        """
        # Split into frames
        frame_length = int(0.02 * self.target_sr)  # 20ms frames
        hop_length = frame_length // 2

        # Calculate energy for each frame
        frames = librosa.util.frame(audio, frame_length=frame_length, hop_length=hop_length)
        energies = np.sum(frames ** 2, axis=0)

        # Assume bottom 10% of energies is noise
        noise_energy = np.percentile(energies, 10)

        # Top 90% is signal
        signal_energy = np.percentile(energies, 90)

        # Calculate SNR
        if noise_energy < 1e-10:
            return 100.0  # Very high SNR

        snr = 10 * np.log10(signal_energy / noise_energy)
        return snr

    def split_on_silence(
        self,
        audio: np.ndarray
    ) -> List[Tuple[np.ndarray, int, int]]:
        """
        Split audio into utterances based on silence.

        Args:
            audio: Input audio array

        Returns:
            List of (audio_chunk, start_sample, end_sample) tuples
        """
        # Detect non-silent intervals
        intervals = librosa.effects.split(
            audio,
            top_db=-self.silence_threshold_db,
            frame_length=2048,
            hop_length=512
        )

        min_samples = int(self.min_utterance_length * self.target_sr)
        max_samples = int(self.max_utterance_length * self.target_sr)

        utterances = []

        for start, end in intervals:
            duration = end - start

            # Skip if too short
            if duration < min_samples:
                continue

            # If within max length, add as is
            if duration <= max_samples:
                chunk = audio[start:end]
                utterances.append((chunk, start, end))
            else:
                # Split long utterance into smaller chunks
                # Try to split at silence within the utterance
                segment = audio[start:end]
                sub_intervals = librosa.effects.split(
                    segment,
                    top_db=-self.silence_threshold_db + 10,  # Less strict
                    frame_length=2048,
                    hop_length=512
                )

                current_start = 0
                for sub_start, sub_end in sub_intervals:
                    if sub_end - current_start >= max_samples:
                        # Add chunk
                        chunk = segment[current_start:sub_start]
                        if len(chunk) >= min_samples:
                            utterances.append((
                                chunk,
                                start + current_start,
                                start + sub_start
                            ))
                        current_start = sub_start

                # Add remaining
                if len(segment) - current_start >= min_samples:
                    chunk = segment[current_start:]
                    utterances.append((
                        chunk,
                        start + current_start,
                        end
                    ))

        return utterances

    def process_file(
        self,
        input_path: Path,
        output_dir: Path,
        base_name: Optional[str] = None,
        split_utterances: bool = True
    ) -> List[dict]:
        """
        Process a single audio file.

        Args:
            input_path: Path to input audio file
            output_dir: Directory to save processed audio
            base_name: Base name for output files (default: use input filename)
            split_utterances: Whether to split into utterances

        Returns:
            List of dictionaries with metadata for each output file
        """
        if base_name is None:
            base_name = input_path.stem

        # Load audio
        audio, orig_sr = self.load_audio(str(input_path))

        # Resample
        audio = self.resample(audio, orig_sr)

        # Remove silence
        audio = self.remove_silence(audio)

        if len(audio) == 0:
            print(f"Warning: {input_path.name} is all silence, skipping")
            return []

        # Normalize loudness
        audio = self.normalize_loudness(audio)

        # Check quality
        clipping = self.detect_clipping(audio)
        snr = self.estimate_snr(audio)

        metadata_list = []

        if split_utterances and len(audio) / self.target_sr > self.max_utterance_length:
            # Split into utterances
            utterances = self.split_on_silence(audio)

            for i, (chunk, start, end) in enumerate(utterances):
                # Quality check
                chunk_snr = self.estimate_snr(chunk)
                chunk_clipping = self.detect_clipping(chunk)

                if chunk_snr < self.min_snr_db:
                    print(f"Warning: {base_name}_{i:04d} has low SNR ({chunk_snr:.1f} dB), skipping")
                    continue

                if chunk_clipping > 1.0:
                    print(f"Warning: {base_name}_{i:04d} has clipping ({chunk_clipping:.1f}%), skipping")
                    continue

                # Save chunk
                output_filename = f"{base_name}_{i:04d}.wav"
                output_path = output_dir / output_filename

                sf.write(
                    str(output_path),
                    chunk,
                    self.target_sr,
                    subtype='PCM_16'
                )

                # Add metadata
                metadata_list.append({
                    'filename': output_filename,
                    'duration': len(chunk) / self.target_sr,
                    'sample_rate': self.target_sr,
                    'snr_db': chunk_snr,
                    'clipping_percent': chunk_clipping,
                    'original_file': input_path.name,
                    'start_time': start / self.target_sr,
                    'end_time': end / self.target_sr
                })
        else:
            # Save as single file
            if snr < self.min_snr_db:
                print(f"Warning: {base_name} has low SNR ({snr:.1f} dB), but saving anyway")

            if clipping > 1.0:
                print(f"Warning: {base_name} has clipping ({clipping:.1f}%)")

            output_filename = f"{base_name}.wav"
            output_path = output_dir / output_filename

            sf.write(
                str(output_path),
                audio,
                self.target_sr,
                subtype='PCM_16'
            )

            metadata_list.append({
                'filename': output_filename,
                'duration': len(audio) / self.target_sr,
                'sample_rate': self.target_sr,
                'snr_db': snr,
                'clipping_percent': clipping,
                'original_file': input_path.name,
                'start_time': 0.0,
                'end_time': len(audio) / self.target_sr
            })

        return metadata_list


def process_directory(
    input_dir: str,
    output_dir: str,
    recursive: bool = False,
    split_utterances: bool = True,
    **processor_kwargs
):
    """
    Process all audio files in a directory.

    Args:
        input_dir: Input directory containing raw audio
        output_dir: Output directory for processed audio
        recursive: Process subdirectories recursively
        split_utterances: Split long audio into utterances
        **processor_kwargs: Additional arguments for AudioProcessor
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Find all audio files
    if recursive:
        audio_files = list(input_path.rglob('*.wav'))
        audio_files += list(input_path.rglob('*.mp3'))
        audio_files += list(input_path.rglob('*.flac'))
    else:
        audio_files = list(input_path.glob('*.wav'))
        audio_files += list(input_path.glob('*.mp3'))
        audio_files += list(input_path.glob('*.flac'))

    print(f"Found {len(audio_files)} audio files")

    # Create processor
    processor = AudioProcessor(**processor_kwargs)

    # Process all files
    all_metadata = []

    for audio_file in tqdm(audio_files, desc="Processing audio"):
        try:
            metadata = processor.process_file(
                audio_file,
                output_path,
                split_utterances=split_utterances
            )
            all_metadata.extend(metadata)
        except Exception as e:
            print(f"Error processing {audio_file}: {e}")
            continue

    # Save metadata
    if all_metadata:
        df = pd.DataFrame(all_metadata)
        metadata_file = output_path / 'metadata.csv'
        df.to_csv(metadata_file, index=False)
        print(f"\nProcessed {len(all_metadata)} audio files")
        print(f"Metadata saved to {metadata_file}")

        # Print statistics
        print(f"\nStatistics:")
        print(f"Total duration: {df['duration'].sum() / 3600:.2f} hours")
        print(f"Average duration: {df['duration'].mean():.2f} seconds")
        print(f"Average SNR: {df['snr_db'].mean():.1f} dB")
        print(f"Files with clipping > 1%: {(df['clipping_percent'] > 1.0).sum()}")
    else:
        print("No audio files were successfully processed")


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description='Process audio files for TTS training'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input directory containing raw audio files'
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Output directory for processed audio files'
    )
    parser.add_argument(
        '--recursive',
        action='store_true',
        help='Process subdirectories recursively'
    )
    parser.add_argument(
        '--no-split',
        action='store_true',
        help='Do not split long audio into utterances'
    )
    parser.add_argument(
        '--sample-rate',
        type=int,
        default=22050,
        help='Target sample rate (default: 22050)'
    )
    parser.add_argument(
        '--target-db',
        type=float,
        default=-23.0,
        help='Target loudness in dB (default: -23.0)'
    )
    parser.add_argument(
        '--min-snr',
        type=float,
        default=20.0,
        help='Minimum acceptable SNR in dB (default: 20.0)'
    )
    parser.add_argument(
        '--max-length',
        type=float,
        default=15.0,
        help='Maximum utterance length in seconds (default: 15.0)'
    )
    parser.add_argument(
        '--min-length',
        type=float,
        default=1.0,
        help='Minimum utterance length in seconds (default: 1.0)'
    )

    args = parser.parse_args()

    # Process directory
    process_directory(
        args.input,
        args.output,
        recursive=args.recursive,
        split_utterances=not args.no_split,
        target_sr=args.sample_rate,
        target_db=args.target_db,
        min_snr_db=args.min_snr,
        max_utterance_length=args.max_length,
        min_utterance_length=args.min_length
    )


if __name__ == '__main__':
    main()
