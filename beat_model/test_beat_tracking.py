#!/usr/bin/env python3
"""
Test script for Beat-Transformer Cog deployment
Tests the model with a sample audio file
"""
import subprocess
import sys
import os
from pathlib import Path

# Configuration
AUDIO_FILE = "/Users/claudiotraspadinioliveira/Documents/Musicas/Repertorio/15. A Cruz Sagrada.mp3"
BEAT_TRANSFORMER_DIR = "/Users/claudiotraspadinioliveira/Documents/projects/AI Models/replicate/Beat-Transformer"

def main():
    # Check if audio file exists
    if not os.path.exists(AUDIO_FILE):
        print(f"❌ Error: Audio file not found: {AUDIO_FILE}")
        sys.exit(1)
    
    print("🎵 Testing Beat-Transformer with Cog")
    print(f"📁 Audio file: {AUDIO_FILE}")
    print(f"📂 Working directory: {BEAT_TRANSFORMER_DIR}")
    print("")
    
    # Change to Beat-Transformer directory
    os.chdir(BEAT_TRANSFORMER_DIR)
    
    # Build the command
    cmd = [
        "cog",
        "predict",
        "-i",
        f"audio=@{AUDIO_FILE}"
    ]
    
    print("🚀 Running prediction...")
    print(f"Command: {' '.join(cmd)}")
    print("")
    
    try:
        # Run the command
        result = subprocess.run(cmd, check=True, capture_output=False, text=True)
        print("")
        print("✅ Test complete!")
        return 0
    except subprocess.CalledProcessError as e:
        print("")
        print(f"❌ Error: Command failed with exit code {e.returncode}")
        return e.returncode
    except FileNotFoundError:
        print("")
        print("❌ Error: 'cog' command not found. Please install Cog first.")
        print("Installation: https://github.com/replicate/cog#install")
        return 1

if __name__ == "__main__":
    sys.exit(main())
