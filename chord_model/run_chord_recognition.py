#!/usr/bin/env python3
"""
Direct Python script to run Chord-CNN-LSTM locally without Docker.
This is faster than using Cog on CPU for local testing.
"""

import sys
import os
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

# Import the existing chord recognition function
from chord_recognition import chord_recognition

def main():
    """Run chord recognition directly"""
    if len(sys.argv) < 2:
        print("Usage: python run_chord_recognition.py <audio_file> [output_file] [chord_vocabulary]")
        print("\nExample:")
        print('  python run_chord_recognition.py "song.mp3" "output.lab" "submission"')
        print("\nChord vocabularies: submission (default), ismir2017, full, extended")
        sys.exit(1)
    
    audio_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "output.lab"
    chord_vocab = sys.argv[3] if len(sys.argv) > 3 else "submission"
    
    # Check if audio file exists
    if not os.path.exists(audio_file):
        print(f"Error: Audio file not found: {audio_file}")
        sys.exit(1)
    
    print(f"Running Chord-CNN-LSTM on: {audio_file}")
    print(f"Output file: {output_file}")
    print(f"Chord vocabulary: {chord_vocab}")
    print()
    
    # Run chord recognition
    success = chord_recognition(audio_file, output_file, chord_vocab)
    
    if success:
        print(f"\n✅ Success! Chord labels saved to: {output_file}")
        
        # Display first few chords
        try:
            with open(output_file, 'r') as f:
                lines = f.readlines()
                print(f"\nDetected {len(lines)} chord segments")
                print("\nFirst 10 chords:")
                for i, line in enumerate(lines[:10]):
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        start, end, chord = parts[0], parts[1], parts[2]
                        print(f"  {float(start):.2f}s - {float(end):.2f}s: {chord}")
        except Exception as e:
            print(f"Could not read output file: {e}")
    else:
        print("\n❌ Chord recognition failed")
        sys.exit(1)

if __name__ == "__main__":
    main()
