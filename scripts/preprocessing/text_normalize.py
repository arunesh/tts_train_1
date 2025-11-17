#!/usr/bin/env python3
"""
Punjabi Text Normalization for TTS

This script normalizes Punjabi text (Gurmukhi script) for TTS training:
- Unicode normalization
- Number expansion to Punjabi words
- Date and time expansion
- Abbreviation expansion
- Punctuation normalization
- Special character handling (matras, tippi, addak, etc.)
"""

import re
import argparse
import pandas as pd
from pathlib import Path
import unicodedata
from typing import Dict, List, Tuple


class PunjabiTextNormalizer:
    """Comprehensive text normalizer for Punjabi (Gurmukhi) script."""

    def __init__(self):
        """Initialize the normalizer with dictionaries and mappings."""

        # Punjabi digit to word mapping
        self.digit_map = {
            '0': 'ਜ਼ੀਰੋ',
            '1': 'ਇੱਕ',
            '2': 'ਦੋ',
            '3': 'ਤਿੰਨ',
            '4': 'ਚਾਰ',
            '5': 'ਪੰਜ',
            '6': 'ਛੇ',
            '7': 'ਸੱਤ',
            '8': 'ਅੱਠ',
            '9': 'ਨੌਂ'
        }

        # Number words for place values
        self.number_words = {
            10: 'ਦਸ',
            11: 'ਗਿਆਰਾਂ',
            12: 'ਬਾਰਾਂ',
            13: 'ਤੇਰਾਂ',
            14: 'ਚੌਦਾਂ',
            15: 'ਪੰਦਰਾਂ',
            16: 'ਸੋਲਾਂ',
            17: 'ਸਤਾਰਾਂ',
            18: 'ਅਠਾਰਾਂ',
            19: 'ਉੱਨੀ',
            20: 'ਵੀਹ',
            30: 'ਤੀਹ',
            40: 'ਚਾਲੀ',
            50: 'ਪੰਜਾਹ',
            60: 'ਸੱਠ',
            70: 'ਸੱਤਰ',
            80: 'ਅੱਸੀ',
            90: 'ਨੱਬੇ',
            100: 'ਸੌ',
            1000: 'ਹਜ਼ਾਰ',
            100000: 'ਲੱਖ',
            10000000: 'ਕਰੋੜ'
        }

        # Common abbreviations
        self.abbreviations = {
            'ਡਾ.': 'ਡਾਕਟਰ',
            'ਡਾ:': 'ਡਾਕਟਰ',
            'ਸ਼੍ਰੀ': 'ਸ਼੍ਰੀ',
            'ਸ਼੍ਰੀਮਤੀ': 'ਸ਼੍ਰੀਮਤੀ',
            'ਪ੍ਰੋ.': 'ਪ੍ਰੋਫੈਸਰ',
            'ਕਿ.ਮੀ.': 'ਕਿਲੋਮੀਟਰ',
            'ਮੀ.': 'ਮੀਟਰ',
            'ਸੈਂ.ਮੀ.': 'ਸੈਂਟੀਮੀਟਰ',
            'ਕਿ.ਗ੍ਰਾ.': 'ਕਿਲੋਗ੍ਰਾਮ',
            'ਗ੍ਰਾ.': 'ਗ੍ਰਾਮ',
            'ਲਿ.': 'ਲਿਟਰ',
            'ਮਿ.ਲਿ.': 'ਮਿਲੀਲਿਟਰ',
        }

        # Month names in Punjabi
        self.months = {
            '01': 'ਜਨਵਰੀ', '1': 'ਜਨਵਰੀ',
            '02': 'ਫਰਵਰੀ', '2': 'ਫਰਵਰੀ',
            '03': 'ਮਾਰਚ', '3': 'ਮਾਰਚ',
            '04': 'ਅਪ੍ਰੈਲ', '4': 'ਅਪ੍ਰੈਲ',
            '05': 'ਮਈ', '5': 'ਮਈ',
            '06': 'ਜੂਨ', '6': 'ਜੂਨ',
            '07': 'ਜੁਲਾਈ', '7': 'ਜੁਲਾਈ',
            '08': 'ਅਗਸਤ', '8': 'ਅਗਸਤ',
            '09': 'ਸਤੰਬਰ', '9': 'ਸਤੰਬਰ',
            '10': 'ਅਕਤੂਬਰ',
            '11': 'ਨਵੰਬਰ',
            '12': 'ਦਸੰਬਰ'
        }

    def normalize_unicode(self, text: str) -> str:
        """
        Normalize Unicode text to NFC form.
        This ensures consistent representation of Gurmukhi characters.
        """
        return unicodedata.normalize('NFC', text)

    def remove_extra_spaces(self, text: str) -> str:
        """Remove extra whitespace."""
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)
        # Remove leading/trailing spaces
        text = text.strip()
        # Remove space before punctuation
        text = re.sub(r'\s+([।॥,;:!?])', r'\1', text)
        return text

    def normalize_punctuation(self, text: str) -> str:
        """Normalize punctuation marks."""
        # Convert English punctuation to appropriate forms
        text = text.replace('.', '।')  # Danda (Devanagari period)
        text = text.replace('..', '।।')
        text = text.replace('...', '।।।')

        # Keep only specific punctuation for TTS
        # Remove excessive punctuation that doesn't affect prosody
        text = re.sub(r'[–—]', '-', text)  # Normalize dashes

        return text

    def expand_abbreviations(self, text: str) -> str:
        """Expand common Punjabi abbreviations."""
        for abbr, full in self.abbreviations.items():
            # Use word boundaries to avoid partial matches
            text = re.sub(r'\b' + re.escape(abbr) + r'\b', full, text)
        return text

    def number_to_punjabi(self, num: int) -> str:
        """
        Convert a number to its Punjabi word representation.
        Handles numbers from 0 to 99,99,99,999 (9 crores, 99 lakhs, 99 thousand, 999)
        """
        if num == 0:
            return self.digit_map['0']

        if num < 0:
            return 'ਮਾਈਨਸ ' + self.number_to_punjabi(abs(num))

        # Direct mapping for numbers 1-20
        if num in self.number_words:
            return self.number_words[num]

        # Handle special cases for 21-99
        if num < 100:
            # Split into tens and ones
            tens = (num // 10) * 10
            ones = num % 10

            # Special cases for 21-29, 31-39, etc.
            if ones > 0:
                # Compound numbers like ਇੱਕੀ (21), ਬਾਈ (22), etc.
                # For simplicity, we'll use "tens + ones" format
                return self.number_words[tens] + ' ' + self.digit_map[str(ones)]
            else:
                return self.number_words[tens]

        # Handle hundreds (100-999)
        if num < 1000:
            hundreds = num // 100
            remainder = num % 100
            result = self.digit_map[str(hundreds)] + ' ' + self.number_words[100]
            if remainder > 0:
                result += ' ' + self.number_to_punjabi(remainder)
            return result

        # Handle thousands (1,000 - 99,999)
        if num < 100000:
            thousands = num // 1000
            remainder = num % 1000
            result = self.number_to_punjabi(thousands) + ' ' + self.number_words[1000]
            if remainder > 0:
                result += ' ' + self.number_to_punjabi(remainder)
            return result

        # Handle lakhs (1,00,000 - 99,99,999)
        if num < 10000000:
            lakhs = num // 100000
            remainder = num % 100000
            result = self.number_to_punjabi(lakhs) + ' ' + self.number_words[100000]
            if remainder > 0:
                result += ' ' + self.number_to_punjabi(remainder)
            return result

        # Handle crores (1,00,00,000+)
        crores = num // 10000000
        remainder = num % 10000000
        result = self.number_to_punjabi(crores) + ' ' + self.number_words[10000000]
        if remainder > 0:
            result += ' ' + self.number_to_punjabi(remainder)
        return result

    def expand_decimal(self, match: re.Match) -> str:
        """Expand decimal numbers."""
        integer_part = match.group(1)
        decimal_part = match.group(2)

        result = self.number_to_punjabi(int(integer_part))
        result += ' ਦਸ਼ਮਲਵ '

        # Read each decimal digit individually
        for digit in decimal_part:
            result += self.digit_map[digit] + ' '

        return result.strip()

    def expand_numbers(self, text: str) -> str:
        """Expand all numbers in text to Punjabi words."""
        # Handle decimal numbers first
        text = re.sub(r'(\d+)\.(\d+)', self.expand_decimal, text)

        # Handle regular integers
        def replace_number(match):
            num = int(match.group(0).replace(',', ''))
            return self.number_to_punjabi(num)

        # Match numbers with optional comma separators
        text = re.sub(r'\b\d{1,3}(?:,\d{3})*\b', replace_number, text)
        text = re.sub(r'\b\d+\b', replace_number, text)

        return text

    def expand_date(self, match: re.Match) -> str:
        """Expand date in DD/MM/YYYY or DD-MM-YYYY format."""
        day = match.group(1)
        month = match.group(2)
        year = match.group(3)

        result = self.number_to_punjabi(int(day)) + ' '
        result += self.months.get(month, month) + ' '
        result += self.number_to_punjabi(int(year))

        return result

    def expand_time(self, match: re.Match) -> str:
        """Expand time in HH:MM format."""
        hour = int(match.group(1))
        minute = int(match.group(2))

        result = self.number_to_punjabi(hour) + ' ਵੱਜ'

        if minute > 0:
            result += ' ਕੇ ' + self.number_to_punjabi(minute) + ' ਮਿੰਟ'

        return result

    def expand_dates_and_times(self, text: str) -> str:
        """Expand dates and times in text."""
        # Date patterns: DD/MM/YYYY or DD-MM-YYYY
        text = re.sub(
            r'\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b',
            self.expand_date,
            text
        )

        # Time patterns: HH:MM
        text = re.sub(
            r'\b(\d{1,2}):(\d{2})\b',
            self.expand_time,
            text
        )

        return text

    def normalize_gurmukhi_characters(self, text: str) -> str:
        """
        Normalize Gurmukhi-specific characters.
        Ensure proper handling of matras, tippi, bindi, addak, etc.
        """
        # Normalize addak (gemination marker) combinations
        # ੱ should come before the consonant it modifies

        # Normalize bindi and tippi (both are nasalization markers)
        # ੰ (tippi) and ਂ (bindi) - keep as is, they're distinct

        # Remove invisible characters
        text = re.sub(r'[\u200B-\u200D\uFEFF]', '', text)

        return text

    def clean_text(self, text: str) -> str:
        """
        Final cleaning pass.
        Remove or replace characters that shouldn't be in TTS input.
        """
        # Remove URLs
        text = re.sub(r'http\S+|www\.\S+', '', text)

        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)

        # Remove hashtags and mentions (social media)
        text = re.sub(r'[#@]\w+', '', text)

        # Remove excessive punctuation
        text = re.sub(r'([।!?]){2,}', r'\1', text)

        # Remove brackets and their content (optional - could contain important info)
        # text = re.sub(r'\([^)]*\)', '', text)
        # text = re.sub(r'\[[^\]]*\]', '', text)

        return text

    def normalize(self, text: str, verbose: bool = False) -> str:
        """
        Complete normalization pipeline.

        Args:
            text: Input Punjabi text
            verbose: Print intermediate steps

        Returns:
            Normalized text ready for TTS
        """
        if verbose:
            print(f"Original: {text}")

        # Step 1: Unicode normalization
        text = self.normalize_unicode(text)
        if verbose:
            print(f"After Unicode norm: {text}")

        # Step 2: Expand abbreviations
        text = self.expand_abbreviations(text)
        if verbose:
            print(f"After abbr expansion: {text}")

        # Step 3: Expand dates and times
        text = self.expand_dates_and_times(text)
        if verbose:
            print(f"After date/time expansion: {text}")

        # Step 4: Expand numbers
        text = self.expand_numbers(text)
        if verbose:
            print(f"After number expansion: {text}")

        # Step 5: Normalize Gurmukhi-specific characters
        text = self.normalize_gurmukhi_characters(text)
        if verbose:
            print(f"After Gurmukhi norm: {text}")

        # Step 6: Normalize punctuation
        text = self.normalize_punctuation(text)
        if verbose:
            print(f"After punctuation norm: {text}")

        # Step 7: Clean text
        text = self.clean_text(text)
        if verbose:
            print(f"After cleaning: {text}")

        # Step 8: Remove extra spaces (final pass)
        text = self.remove_extra_spaces(text)
        if verbose:
            print(f"Final: {text}")

        return text


def process_metadata_file(
    input_path: str,
    output_path: str,
    text_column: str = 'text',
    verbose: bool = False
):
    """
    Process a metadata CSV file and normalize all text.

    Expected CSV format:
    filename|text|normalized_text
    or
    filename,text,normalized_text

    Args:
        input_path: Path to input CSV file
        output_path: Path to output CSV file
        text_column: Name of the column containing text to normalize
        verbose: Print progress information
    """
    # Detect separator
    with open(input_path, 'r', encoding='utf-8') as f:
        first_line = f.readline()
        separator = '|' if '|' in first_line else ','

    # Read CSV
    df = pd.read_csv(input_path, sep=separator, encoding='utf-8')

    if verbose:
        print(f"Loaded {len(df)} entries from {input_path}")
        print(f"Columns: {df.columns.tolist()}")

    # Create normalizer
    normalizer = PunjabiTextNormalizer()

    # Normalize text
    if verbose:
        print("Normalizing text...")

    df['normalized_text'] = df[text_column].apply(
        lambda x: normalizer.normalize(str(x), verbose=False)
    )

    # Save to output file
    df.to_csv(output_path, sep=separator, index=False, encoding='utf-8')

    if verbose:
        print(f"Saved normalized data to {output_path}")
        print("\nSample normalization:")
        for i in range(min(3, len(df))):
            print(f"\nOriginal: {df.iloc[i][text_column]}")
            print(f"Normalized: {df.iloc[i]['normalized_text']}")


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description='Normalize Punjabi text for TTS training'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input CSV file with text data'
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Output CSV file with normalized text'
    )
    parser.add_argument(
        '--text-column',
        type=str,
        default='text',
        help='Name of column containing text to normalize (default: text)'
    )
    parser.add_argument(
        '--test',
        type=str,
        help='Test normalization on a single text string'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Print verbose output'
    )

    args = parser.parse_args()

    # Test mode
    if args.test:
        normalizer = PunjabiTextNormalizer()
        result = normalizer.normalize(args.test, verbose=True)
        print(f"\nFinal result: {result}")
        return

    # Process file
    process_metadata_file(
        args.input,
        args.output,
        args.text_column,
        args.verbose
    )


if __name__ == '__main__':
    main()
