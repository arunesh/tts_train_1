#!/usr/bin/env python3
"""
Forced Alignment using Montreal Forced Aligner (MFA)

This script performs forced alignment between audio and text transcriptions
to generate phoneme-level and word-level timing information for TTS training.

Requirements:
    - Montreal Forced Aligner (conda install -c conda-forge montreal-forced-aligner)
    - Acoustic model for Punjabi (or multilingual model)
    - Dictionary (phoneme pronunciation dictionary)
"""

import argparse
import subprocess
import json
from pathlib import Path
from typing import List, Dict
import pandas as pd
from tqdm import tqdm
import shutil


class ForcedAligner:
    """Wrapper for Montreal Forced Aligner."""

    def __init__(
        self,
        acoustic_model: str = 'english_mfa',
        dictionary: str = None,
        use_pretrained: bool = True
    ):
        """
        Initialize forced aligner.

        Args:
            acoustic_model: Name of pretrained acoustic model or path to custom model
            dictionary: Path to pronunciation dictionary
            use_pretrained: Use pretrained models from MFA
        """
        self.acoustic_model = acoustic_model
        self.dictionary = dictionary
        self.use_pretrained = use_pretrained

    def check_mfa_installation(self) -> bool:
        """Check if MFA is installed."""
        try:
            result = subprocess.run(
                ['mfa', 'version'],
                capture_output=True,
                text=True
            )
            print(f"MFA version: {result.stdout.strip()}")
            return True
        except FileNotFoundError:
            print("Error: Montreal Forced Aligner not found")
            print("Install with: conda install -c conda-forge montreal-forced-aligner")
            return False

    def list_available_models(self):
        """List available pretrained models."""
        print("Available acoustic models:")
        subprocess.run(['mfa', 'model', 'list', 'acoustic'])

        print("\nAvailable dictionaries:")
        subprocess.run(['mfa', 'model', 'list', 'dictionary'])

    def download_model(self, model_type: str, model_name: str):
        """
        Download a pretrained model.

        Args:
            model_type: 'acoustic' or 'dictionary'
            model_name: Name of the model to download
        """
        print(f"Downloading {model_type} model: {model_name}")
        subprocess.run([
            'mfa', 'model', 'download', model_type, model_name
        ])

    def prepare_corpus(
        self,
        audio_dir: Path,
        metadata_file: Path,
        output_dir: Path,
        text_column: str = 'normalized_text'
    ):
        """
        Prepare corpus in MFA format.

        MFA expects:
        - Audio files: .wav
        - Text files: .txt (same name as audio, one line per file)

        Args:
            audio_dir: Directory containing audio files
            metadata_file: CSV file with filenames and transcriptions
            output_dir: Output directory for MFA corpus
            text_column: Column name containing text transcriptions
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Read metadata
        df = pd.read_csv(metadata_file)

        print(f"Preparing corpus with {len(df)} files...")

        for _, row in tqdm(df.iterrows(), total=len(df)):
            filename = row['filename']
            text = row[text_column]

            # Copy audio file
            audio_src = audio_dir / filename
            audio_dst = output_dir / filename

            if audio_src.exists():
                shutil.copy2(audio_src, audio_dst)

                # Create corresponding text file
                text_file = output_dir / f"{Path(filename).stem}.txt"
                with open(text_file, 'w', encoding='utf-8') as f:
                    f.write(text.strip())
            else:
                print(f"Warning: Audio file not found: {audio_src}")

        print(f"Corpus prepared in {output_dir}")

    def create_punjabi_dictionary(self, output_path: Path):
        """
        Create a basic Punjabi pronunciation dictionary.

        This is a simplified version. For production use, you should create
        a comprehensive dictionary with proper IPA or custom phoneme mappings.

        Args:
            output_path: Path to save dictionary file
        """
        # Basic Punjabi phoneme inventory
        # This is a simplified version - expand based on your phoneme set
        dictionary_content = """
# Punjabi Pronunciation Dictionary
# Format: WORD<tab>PHONEME1 PHONEME2 ...

# This is a placeholder. You need to create a proper dictionary
# mapping Gurmukhi words to phonemes for your specific phoneme set.

# Example entries (using IPA-like notation):
# ਸਤ    s ə t
# ਸ਼੍ਰੀ  ʃ r i
# ਅਕਾਲ  ə k a l

# For TTS, you can also generate pronunciations automatically using:
# 1. Grapheme-to-phoneme (G2P) model
# 2. Rule-based conversion (Gurmukhi to phonemes)
# 3. Manual annotation for a seed dictionary

# Note: MFA also supports training a G2P model from your dictionary
"""

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(dictionary_content.strip())

        print(f"Placeholder dictionary created at {output_path}")
        print("IMPORTANT: You need to populate this with actual Punjabi pronunciations!")

    def train_dictionary(
        self,
        corpus_dir: Path,
        output_path: Path
    ):
        """
        Train a G2P model from a corpus (requires existing dictionary).

        Args:
            corpus_dir: Path to MFA corpus
            output_path: Path to save trained G2P model
        """
        print("Training G2P model...")
        subprocess.run([
            'mfa', 'train_g2p',
            str(corpus_dir),
            str(output_path)
        ])

    def align(
        self,
        corpus_dir: Path,
        output_dir: Path,
        num_jobs: int = 4
    ):
        """
        Perform forced alignment.

        Args:
            corpus_dir: Path to prepared MFA corpus
            output_dir: Path to save alignment results
            num_jobs: Number of parallel jobs
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print("Running forced alignment...")
        print(f"Corpus: {corpus_dir}")
        print(f"Output: {output_dir}")
        print(f"Model: {self.acoustic_model}")
        print(f"Dictionary: {self.dictionary}")

        # Build MFA command
        cmd = [
            'mfa', 'align',
            str(corpus_dir),
            str(self.dictionary),
            str(self.acoustic_model),
            str(output_dir),
            '--clean',
            '--num_jobs', str(num_jobs)
        ]

        # Run alignment
        try:
            result = subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True
            )
            print("Alignment completed successfully!")
            print(result.stdout)
        except subprocess.CalledProcessError as e:
            print("Alignment failed!")
            print(e.stderr)
            raise

    def train_acoustic_model(
        self,
        corpus_dir: Path,
        output_path: Path,
        num_jobs: int = 4
    ):
        """
        Train a custom acoustic model from aligned data.

        Args:
            corpus_dir: Path to MFA corpus
            output_path: Path to save trained model
            num_jobs: Number of parallel jobs
        """
        print("Training acoustic model...")
        subprocess.run([
            'mfa', 'train',
            str(corpus_dir),
            str(self.dictionary),
            str(output_path),
            '--num_jobs', str(num_jobs)
        ])

    def parse_textgrid(self, textgrid_path: Path) -> Dict:
        """
        Parse TextGrid file to extract alignment information.

        Args:
            textgrid_path: Path to TextGrid file

        Returns:
            Dictionary with word and phoneme alignments
        """
        # This is a simplified parser
        # For production, use a proper TextGrid parser like 'praatio' or 'textgrid'

        alignments = {
            'words': [],
            'phones': []
        }

        try:
            import textgrid
            tg = textgrid.TextGrid.fromFile(str(textgrid_path))

            # Extract word tier
            if len(tg.tiers) > 0:
                word_tier = tg.tiers[0]
                for interval in word_tier:
                    if interval.mark.strip():
                        alignments['words'].append({
                            'word': interval.mark,
                            'start': interval.minTime,
                            'end': interval.maxTime
                        })

            # Extract phone tier
            if len(tg.tiers) > 1:
                phone_tier = tg.tiers[1]
                for interval in phone_tier:
                    if interval.mark.strip():
                        alignments['phones'].append({
                            'phone': interval.mark,
                            'start': interval.minTime,
                            'end': interval.maxTime
                        })

        except ImportError:
            print("Warning: 'textgrid' package not installed")
            print("Install with: pip install textgrid")
            print("Skipping TextGrid parsing")

        return alignments

    def export_alignments(
        self,
        textgrid_dir: Path,
        output_file: Path,
        format: str = 'json'
    ):
        """
        Export all alignments to a single file.

        Args:
            textgrid_dir: Directory containing TextGrid files
            output_file: Output file path
            format: Output format ('json' or 'csv')
        """
        textgrid_files = list(textgrid_dir.glob('*.TextGrid'))

        all_alignments = {}

        for tg_file in tqdm(textgrid_files, desc="Parsing TextGrids"):
            basename = tg_file.stem
            alignments = self.parse_textgrid(tg_file)
            all_alignments[basename] = alignments

        if format == 'json':
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(all_alignments, f, indent=2, ensure_ascii=False)
        elif format == 'csv':
            # Flatten to CSV format
            rows = []
            for basename, aligns in all_alignments.items():
                for phone in aligns['phones']:
                    rows.append({
                        'filename': basename,
                        'type': 'phone',
                        'label': phone['phone'],
                        'start': phone['start'],
                        'end': phone['end']
                    })
                for word in aligns['words']:
                    rows.append({
                        'filename': basename,
                        'type': 'word',
                        'label': word['word'],
                        'start': word['start'],
                        'end': word['end']
                    })

            df = pd.DataFrame(rows)
            df.to_csv(output_file, index=False)

        print(f"Alignments exported to {output_file}")


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description='Perform forced alignment for TTS training'
    )

    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Prepare corpus command
    prepare_parser = subparsers.add_parser('prepare', help='Prepare corpus for MFA')
    prepare_parser.add_argument('--audio', required=True, help='Audio directory')
    prepare_parser.add_argument('--metadata', required=True, help='Metadata CSV file')
    prepare_parser.add_argument('--output', required=True, help='Output corpus directory')
    prepare_parser.add_argument('--text-column', default='normalized_text', help='Text column name')

    # Align command
    align_parser = subparsers.add_parser('align', help='Run forced alignment')
    align_parser.add_argument('--corpus', required=True, help='MFA corpus directory')
    align_parser.add_argument('--output', required=True, help='Output alignment directory')
    align_parser.add_argument('--model', default='english_mfa', help='Acoustic model name')
    align_parser.add_argument('--dictionary', required=True, help='Pronunciation dictionary')
    align_parser.add_argument('--num-jobs', type=int, default=4, help='Number of parallel jobs')

    # Export command
    export_parser = subparsers.add_parser('export', help='Export alignments')
    export_parser.add_argument('--input', required=True, help='TextGrid directory')
    export_parser.add_argument('--output', required=True, help='Output file')
    export_parser.add_argument('--format', choices=['json', 'csv'], default='json', help='Output format')

    # List models command
    subparsers.add_parser('list-models', help='List available pretrained models')

    # Create dictionary command
    dict_parser = subparsers.add_parser('create-dict', help='Create placeholder Punjabi dictionary')
    dict_parser.add_argument('--output', required=True, help='Output dictionary file')

    args = parser.parse_args()

    # Create aligner instance
    aligner = ForcedAligner()

    # Check MFA installation
    if not aligner.check_mfa_installation() and args.command != 'create-dict':
        return

    # Execute command
    if args.command == 'prepare':
        aligner.prepare_corpus(
            Path(args.audio),
            Path(args.metadata),
            Path(args.output),
            args.text_column
        )

    elif args.command == 'align':
        aligner.dictionary = args.dictionary
        aligner.acoustic_model = args.model
        aligner.align(
            Path(args.corpus),
            Path(args.output),
            args.num_jobs
        )

    elif args.command == 'export':
        aligner.export_alignments(
            Path(args.input),
            Path(args.output),
            args.format
        )

    elif args.command == 'list-models':
        aligner.list_available_models()

    elif args.command == 'create-dict':
        aligner.create_punjabi_dictionary(Path(args.output))

    else:
        parser.print_help()


if __name__ == '__main__':
    main()
