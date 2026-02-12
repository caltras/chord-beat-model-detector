
import torch
import demucs.separate
import shlex
import subprocess
import sys
from pathlib import Path

def separate_audio(audio_path, output_dir, device="cuda"):
    """
    Separate audio into stems using Demucs.
    Returns the path to the directory containing the stems.
    """
    print(f"Separating audio with Demucs on {device}...")
    
    # Construct command for demucs
    # We use subprocess to call demucs as it's the most reliable way to use its CLI interface from code
    # without fighting its internal hydra configuration
    cmd = [
        sys.executable, "-m", "demucs.separate",
        "-o", str(output_dir),
        "-n", "htdemucs", # Use htdemucs (fast and good)
        "--device", device,
        str(audio_path)
    ]
    
    try:
        subprocess.check_call(cmd)
        
        # Demucs outputs to output_dir/htdemucs/{track_name}/
        track_name = Path(audio_path).stem
        stems_dir = Path(output_dir) / "htdemucs" / track_name
        return stems_dir
    except subprocess.CalledProcessError as e:
        print(f"Demucs separation failed: {e}")
        raise

if __name__ == "__main__":
    # Test
    if len(sys.argv) > 1:
        separate_audio(sys.argv[1], "test_output", "cpu")
