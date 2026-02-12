import runpod
import torch
import numpy as np
import librosa
import os
import sys
import tempfile
import requests
from pathlib import Path
import json

# Add model directories to path
sys.path.insert(0, str(Path(__file__).parent / "beat_model" / "code"))
sys.path.insert(0, str(Path(__file__).parent / "chord_model"))

# Import Beat-Transformer modules
from beat_model.code.DilatedTransformer import Demixed_DilatedTransformerModel
from madmom.features.beats import DBNBeatTrackingProcessor
from madmom.features.downbeats import DBNDownBeatTrackingProcessor

# Import Chord-CNN-LSTM modules
# Note: chord_model is in sys.path, so we import directly to avoid 'Invalid network type'
# due to conflicting module paths (root vs chord_model.root)
from chordnet_ismir_naive import ChordNet
from mir.nn.train import NetworkInterface
from extractors.cqt import CQTV2
from mir import io, DataEntry
from extractors.xhmm_ismir import XHMMDecoder
from settings import DEFAULT_SR, DEFAULT_HOP_LENGTH

# Global models
beat_model = None
beat_tracker = None
downbeat_tracker = None
chord_models = []
chord_hmm_decoders = {}
device = "cuda" if torch.cuda.is_available() else "cpu"

def download_file(url):
    """Download file from URL to a temporary file"""
    response = requests.get(url, stream=True)
    if response.status_code != 200:
        raise Exception(f"Failed to download file: {response.status_code}")
    
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    with open(temp_file.name, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    return temp_file.name

def init_beat_model():
    """Initialize Beat-Transformer model"""
    global beat_model, beat_tracker, downbeat_tracker
    print("Loading Beat-Transformer model...")
    
    beat_model = Demixed_DilatedTransformerModel(
        attn_len=5, instr=5, ntoken=2, dmodel=256, nhead=8, d_hid=1024, nlayers=9, norm_first=True
    )
    
    checkpoint_path = Path(__file__).parent / "beat_model" / "checkpoint" / "fold_4_trf_param.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    beat_model.load_state_dict(checkpoint['state_dict'])
    beat_model.to(device)
    beat_model.eval()
    
    beat_tracker = DBNBeatTrackingProcessor(
        min_bpm=40.0, max_bpm=240.0, fps=44100/1024, transition_lambda=100, observation_lambda=6, threshold=0.1
    )
    
    downbeat_tracker = DBNDownBeatTrackingProcessor(
        beats_per_bar=[2, 3, 4, 5, 6, 7, 8], min_bpm=40.0, max_bpm=240.0, fps=44100/1024, transition_lambda=100, observation_lambda=6, threshold=0.1
    )
    print("Beat-Transformer loaded.")

def init_chord_model():
    """Initialize Chord-CNN-LSTM model"""
    global chord_models, chord_hmm_decoders
    print("Loading Chord-CNN-LSTM model...")
    
    # Load 5 model checkpoints
    for i in range(5):
        model_path = Path(__file__).parent / "chord_model" / "cache_data" / f"joint_chord_net_ismir_naive_v1.0_reweight(0.0,10.0)_s{i}.best"
        try:
            net = NetworkInterface(ChordNet(None), str(model_path), load_checkpoint=True, load_path=str(model_path.parent))
            # NetworkInterface handles device placement internally, typically CPU is safer for inference if issues arise
            # But we can try to force CUDA if implemented correctly
            chord_models.append(net)
        except Exception as e:
            print(f"Failed to load chord model {i}: {e}")

    # Load HMM decoders
    vocab = 'submission'
    template_file = Path(__file__).parent / "chord_model" / "data" / f'{vocab}_chord_list.txt'
    if template_file.exists():
        chord_hmm_decoders[vocab] = XHMMDecoder(template_file=str(template_file))
    
    print(f"Chord-CNN-LSTM loaded with {len(chord_models)} sub-models.")

# ... imports ...
from demucs_wrapper import separate_audio

# ... (init_beat_model, init_chord_model same as before) ...

def run_beat_inference(audio_path, use_demucs=True):
    """Run Beat-Transformer inference with optional Demucs separation"""
    
    if use_demucs:
        # 1. Separate audio with Demucs
        with tempfile.TemporaryDirectory() as temp_dir:
            print("Running source separation...")
            stems_dir = separate_audio(audio_path, temp_dir, device=device)
            
            # 2. Load stems
            stems = {}
            for stem_name in ["vocals", "drums", "bass", "other"]:
                stem_path = stems_dir / f"{stem_name}.wav"
                if stem_path.exists():
                    y, sr = librosa.load(str(stem_path), sr=44100, mono=True)
                    stems[stem_name] = y
                else:
                    print(f"Warning: Stem {stem_name} not found!")
                    stems[stem_name] = np.zeros(1)
            
            # 3. Construct 5-channel input
            min_len = min(len(s) for s in stems.values())
            
            specs = []
            ordered_stems = [stems["vocals"], stems["drums"], stems["bass"], stems["other"], stems["other"]]
            
            for y in ordered_stems:
                y_trimmed = y[:min_len]
                mel = librosa.feature.melspectrogram(y=y_trimmed, sr=44100, n_fft=2048, hop_length=1024, n_mels=128, fmin=30, fmax=11000)
                mel_db = librosa.power_to_db(mel, ref=np.max).T
                specs.append(mel_db)
                
            demixed_spec = np.stack(specs, axis=0) # (5, time, 128)
            
    else:
        # Fallback: Naive duplication of original audio
        print("Skipping source separation (use_demucs=False). Using original audio.")
        y, sr = librosa.load(audio_path, sr=44100, mono=True)
        mel = librosa.feature.melspectrogram(y=y, sr=44100, n_fft=2048, hop_length=1024, n_mels=128, fmin=30, fmax=11000)
        mel_db = librosa.power_to_db(mel, ref=np.max).T
        
        # Duplicate 5 times
        specs = [mel_db] * 5
        demixed_spec = np.stack(specs, axis=0) # (5, time, 128)

    # 4. Run inference
    with torch.no_grad():
        model_input = torch.from_numpy(demixed_spec).float().unsqueeze(0).to(device)
        # Pad context
        padding = torch.zeros((1, 5, 32, 128)).to(device)
        model_input = torch.cat([padding, model_input], dim=2)
        
        activation, _ = beat_model(model_input)
        beat_activation = torch.sigmoid(activation[0, :, 0]).cpu().numpy()[32:]
        downbeat_activation = torch.sigmoid(activation[0, :, 1]).cpu().numpy()[32:]
        
    beat_times = beat_tracker(beat_activation)
    combined_act = np.concatenate((
        np.maximum(beat_activation - downbeat_activation, np.zeros(beat_activation.shape))[:, np.newaxis],
        downbeat_activation[:, np.newaxis]
    ), axis=-1)
    downbeat_pred = downbeat_tracker(combined_act)
    downbeat_times = downbeat_pred[downbeat_pred[:, 1] == 1][:, 0]
        
    return beat_times, downbeat_times

def run_chord_inference(audio_path):
    """Run Chord-CNN-LSTM inference"""
    # Extract features
    y, sr = librosa.load(audio_path, sr=DEFAULT_SR)
    entry = DataEntry()
    entry.music = y
    entry.prop.set('sr', sr)
    entry.prop.set('hop_length', DEFAULT_HOP_LENGTH)
    
    entry.append_extractor(CQTV2, 'cqt')
    cqt = entry.cqt
    
    # Inference
    probs = []
    for model in chord_models:
        probs.append(model.inference(cqt))
    
    if not probs:
        print("WARNING: No chord models available for inference.")
        return []

    averaged_probs = [np.mean([p[i] for p in probs], axis=0) for i in range(len(probs[0]))]
    
    # Decode
    vocab = 'submission'
    decoder = chord_hmm_decoders.get(vocab)
    chordlab = decoder.decode_to_chordlab(entry, averaged_probs, False)
    
    return chordlab

def handler(event):
    """Main handler function"""
    try:
        job_input = event.get("input", {})
        audio_url = job_input.get("audio")
        
        if not audio_url:
            return {"error": "Missing 'audio' URL in input"}
            
        audio_path = download_file(audio_url)
        print(f"Downloaded audio to {audio_path}")
        
        # Get options
        use_demucs = job_input.get("use_demucs", True)

        # Run Beat Detection
        beat_times, downbeat_times = run_beat_inference(audio_path, use_demucs=use_demucs)
        
        # Run Chord Detection
        chordlab = run_chord_inference(audio_path)
        
        # Format results
        beats = [float(t) for t in beat_times]
        downbeats = [float(t) for t in downbeat_times]
        
        chords = []
        for segment in chordlab:
            chords.append({
                "start": float(segment[0]),
                "end": float(segment[1]),
                "chord": str(segment[2])
            })
            
        # Clean up
        os.remove(audio_path)
        
        return {
            "beats": beats,
            "downbeats": downbeats,
            "chords": chords
        }
        
    except Exception as e:
        return {"error": str(e)}

# Init models on startup
init_beat_model()
init_chord_model()

runpod.serverless.start({"handler": handler})
