import sys
import os
import json
from unittest.mock import MagicMock

# Mock runpod before importing handler
sys.modules["runpod"] = MagicMock()
sys.modules["runpod.serverless"] = MagicMock()

try:
    import handler
except ImportError:
    # Add current directory to path if running from parent
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    import handler

def main():
    if len(sys.argv) < 2:
        print("Usage: python run_local.py <audio_url_or_path>")
        print("Example: python run_local.py https://example.com/song.mp3")
        sys.exit(1)

    audio_source = sys.argv[1]
    use_demucs = "--no-demucs" not in sys.argv
    
    # Handle local files by converting to file:// URL if needed
    # (The handler expects a URL and uses requests.get, so we might need to patch download_file
    # if we want to support local paths better, but for now let's assume URLs or patch it)
    
    if os.path.exists(audio_source):
        # Patch download_file to just return the local path
        print(f"Detected local file: {audio_source}")
        original_download = handler.download_file
        handler.download_file = lambda url: url # Return path as is
        
    start_job = {
        "input": {
            "audio": audio_source,
            "use_demucs": use_demucs
        }
    }
    
    print(f"Running handler with audio: {audio_source}")
    print(f"Demucs enabled: {use_demucs}")
    
    try:
        # Ensure models are loaded (handler.py does this on import, but we can call init if needed)
        # handler.init_beat_model()
        # handler.init_chord_model()
        
        result = handler.handler(start_job)
        
        if "error" in result:
            print("\nError:", result["error"])
        else:
            print("\n--- Result ---")
            print(f"BPM: {result.get('bpm')}")
            print(f"Beats found: {len(result.get('beats', []))}")
            print(f"Chords found: {len(result.get('chords', []))}")
            
            # Save full result
            output_file = "local_result.json"
            with open(output_file, "w") as f:
                json.dump(result, f, indent=2)
            print(f"\nFull result saved to {output_file}")
            
    except Exception as e:
        print(f"\nExecution failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
