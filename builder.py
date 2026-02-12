import os
from pathlib import Path
import demucs.pretrained

def check_models():
    """Verify that model files exist"""
    base_dir = Path(__file__).parent
    
    # Check Beat-Transformer checkpoint
    beat_ckpt = base_dir / "beat_model" / "checkpoint" / "fold_4_trf_param.pt"
    if not beat_ckpt.exists():
        print(f"WARNING: Beat-Transformer checkpoint not found at {beat_ckpt}")
        # Add download logic here if needed
        
    # Check Chord-CNN-LSTM cache_data
    chord_cache = base_dir / "chord_model" / "cache_data"
    if not chord_cache.exists():
        print(f"WARNING: Chord-CNN-LSTM cache_data not found at {chord_cache}")
        
    # Download Demucs model
    print("Pre-downloading Demucs model 'htdemucs'...")
    try:
        demucs.pretrained.get_model("htdemucs")
        print("Demucs model downloaded.")
    except Exception as e:
        print(f"Failed to download Demucs model: {e}")
        
    print("Model check complete.")

if __name__ == "__main__":
    check_models()
