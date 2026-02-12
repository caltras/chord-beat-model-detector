#!/usr/bin/env python3
"""
Python test script for Chord-CNN-LSTM model
Allows testing the model with different audio files and parameters
"""

import subprocess
import sys
import json
from pathlib import Path

def test_chord_recognition(
    audio_file: str,
    chord_vocabulary: str = "submission",
    return_lab_file: bool = False
):
    """
    Test the Chord-CNN-LSTM model with the given parameters.
    
    Args:
        audio_file: Path to the audio file
        chord_vocabulary: Chord vocabulary to use (submission, ismir2017, full, extended)
        return_lab_file: Whether to return a .lab file
    """
    # Check if audio file exists
    audio_path = Path(audio_file)
    if not audio_path.exists():
        print(f"Error: Audio file not found: {audio_file}")
        sys.exit(1)
    
    print(f"Testing Chord-CNN-LSTM model...")
    print(f"Audio file: {audio_file}")
    print(f"Chord vocabulary: {chord_vocabulary}")
    print(f"Return LAB file: {return_lab_file}")
    print()
    
    # Build the cog predict command
    cmd = [
        "cog", "predict",
        "-i", f"audio=@{audio_file}",
        "-i", f"chord_vocabulary={chord_vocabulary}",
        "-i", f"return_lab_file={str(return_lab_file).lower()}"
    ]
    
    try:
        # Run the command
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )
        
        print("Output:")
        print(result.stdout)
        
        # Try to parse JSON output
        try:
            # Extract JSON from output (it may have other text)
            output_lines = result.stdout.strip().split('\n')
            for line in output_lines:
                if line.strip().startswith('{'):
                    output_json = json.loads(line)
                    print("\n=== Parsed Results ===")
                    print(f"Number of chord segments: {output_json.get('num_segments', 'N/A')}")
                    print(f"Number of unique chords: {output_json.get('num_unique_chords', 'N/A')}")
                    print(f"Audio duration: {output_json.get('audio_duration', 'N/A'):.2f}s")
                    
                    # Show first few chord segments
                    segments = output_json.get('chord_segments', [])
                    if segments:
                        print("\nFirst 10 chord segments:")
                        for i, seg in enumerate(segments[:10]):
                            print(f"  {seg['start_time']:.2f}s - {seg['end_time']:.2f}s: {seg['chord']}")
                    
                    if 'warning' in output_json:
                        print(f"\n⚠️  Warning: {output_json['warning']}")
                    
                    break
        except (json.JSONDecodeError, ValueError) as e:
            print(f"\nNote: Could not parse JSON output: {e}")
        
        print("\n✅ Test complete!")
        
    except subprocess.CalledProcessError as e:
        print(f"Error running cog predict:")
        print(e.stderr)
        sys.exit(1)

if __name__ == "__main__":
    # Default audio file
    default_audio = "/Users/claudiotraspadinioliveira/Documents/Musicas/Repertorio/15. A Cruz Sagrada.mp3"
    
    # Parse command line arguments
    audio_file = sys.argv[1] if len(sys.argv) > 1 else default_audio
    chord_vocab = sys.argv[2] if len(sys.argv) > 2 else "submission"
    return_lab = sys.argv[3].lower() == "true" if len(sys.argv) > 3 else False
    
    test_chord_recognition(audio_file, chord_vocab, return_lab)
