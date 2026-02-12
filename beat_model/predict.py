"""
Cog Predictor for Beat-Transformer model on Replicate.
Performs beat and downbeat tracking on audio files.
"""
import os
import sys
from pathlib import Path
from typing import Any, Dict, List
import json
import tempfile

# Fix for Python 3.10+ compatibility with madmom
import collections
import collections.abc
collections.MutableSequence = collections.abc.MutableSequence

# Add code directory to path
sys.path.insert(0, str(Path(__file__).parent / "code"))

import numpy as np
import torch
import librosa
import soundfile as sf

# Fix for NumPy 1.20+ compatibility
try:
    np.float = float
    np.int = int
except Exception:
    pass

from cog import BasePredictor, Input, Path as CogPath

# Import Beat-Transformer modules
from DilatedTransformer import Demixed_DilatedTransformerModel
from madmom.features.beats import DBNBeatTrackingProcessor
from madmom.features.downbeats import DBNDownBeatTrackingProcessor


class Predictor(BasePredictor):
    """Beat-Transformer predictor for Replicate"""
    
    def setup(self):
        """Load the model into memory"""
        print("Loading Beat-Transformer model...")
        
        # Set device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Initialize model
        self.model = Demixed_DilatedTransformerModel(
            attn_len=5,
            instr=5,
            ntoken=2,
            dmodel=256,
            nhead=8,
            d_hid=1024,
            nlayers=9,
            norm_first=True
        )
        
        # Load checkpoint
        checkpoint_path = Path(__file__).parent / "checkpoint" / "fold_4_trf_param.pt"
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize beat tracking processors
        self.beat_tracker = DBNBeatTrackingProcessor(
            min_bpm=40.0,
            max_bpm=240.0,
            fps=44100/1024,
            transition_lambda=100,
            observation_lambda=6,
            num_tempi=None,
            threshold=0.1
        )
        
        self.downbeat_tracker = DBNDownBeatTrackingProcessor(
            beats_per_bar=[2, 3, 4, 5, 6, 7, 8],
            min_bpm=40.0,
            max_bpm=240.0,
            fps=44100/1024,
            transition_lambda=100,
            observation_lambda=6,
            num_tempi=None,
            threshold=0.1
        )
        
        print("Model loaded successfully!")
    
    def demix_and_extract_spectrogram(self, audio_path: str) -> np.ndarray:
        """
        Extract mel-spectrogram from audio without demixing.
        Uses a single-channel approach for simpler deployment.
        For better accuracy, you can add Spleeter demixing later.
        """
        # Load audio
        audio, sr = librosa.load(audio_path, sr=44100, mono=True)
        
        # Compute mel-spectrogram with Beat-Transformer parameters
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=sr,
            n_fft=2048,
            hop_length=1024,
            n_mels=128,
            fmin=30,
            fmax=11000
        )
        
        # Convert to log scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Transpose to (time, mel_bins)
        mel_spec_db = mel_spec_db.T
        
        # Create 5-channel input by repeating the single channel
        # This maintains compatibility with the model architecture
        # Shape: (5, time, 128)
        demixed_spec = np.stack([mel_spec_db] * 5, axis=0)
        
        return demixed_spec
    
    def run_inference(self, demixed_spec: np.ndarray) -> tuple:
        """Run beat tracking inference on demixed spectrogram"""
        instr, time_frames, mel_bins = demixed_spec.shape
        
        # Process in chunks if needed
        MAX_FRAMES = 6000
        OVERLAP_FRAMES = 1500
        FRAMES_PER_SECOND = 44100 / 1024
        
        if time_frames > MAX_FRAMES:
            # Process in overlapping chunks
            beat_activation = np.zeros(time_frames)
            downbeat_activation = np.zeros(time_frames)
            
            for start_frame in range(0, time_frames, MAX_FRAMES - OVERLAP_FRAMES):
                end_frame = min(start_frame + MAX_FRAMES, time_frames)
                spec_chunk = demixed_spec[:, start_frame:end_frame, :]
                
                # Run model
                with torch.no_grad():
                    model_input = torch.from_numpy(spec_chunk).float().unsqueeze(0)
                    
                    # Add context padding
                    batch, instr, time, mel_bins = model_input.shape
                    context_frames = 32
                    
                    if start_frame == 0:
                        padding = torch.zeros((batch, instr, context_frames, mel_bins))
                        model_input = torch.cat([padding, model_input], dim=2)
                        has_padding = True
                    else:
                        has_padding = False
                    
                    model_input = model_input.to(self.device)
                    activation, _ = self.model(model_input)
                    
                    beat_act = torch.sigmoid(activation[0, :, 0]).cpu().numpy()
                    downbeat_act = torch.sigmoid(activation[0, :, 1]).cpu().numpy()
                    
                    if has_padding:
                        beat_act = beat_act[context_frames:]
                        downbeat_act = downbeat_act[context_frames:]
                
                # Blend chunks
                chunk_len = len(beat_act)
                if start_frame == 0:
                    beat_activation[start_frame:start_frame + chunk_len] = beat_act
                    downbeat_activation[start_frame:start_frame + chunk_len] = downbeat_act
                else:
                    overlap_start = start_frame
                    overlap_end = min(start_frame + OVERLAP_FRAMES, start_frame + chunk_len)
                    overlap_len = overlap_end - overlap_start
                    
                    if overlap_len > 0:
                        weights = np.linspace(0, 1, overlap_len)
                        beat_activation[overlap_start:overlap_end] = (
                            beat_activation[overlap_start:overlap_end] * (1 - weights) +
                            beat_act[:overlap_len] * weights
                        )
                        downbeat_activation[overlap_start:overlap_end] = (
                            downbeat_activation[overlap_start:overlap_end] * (1 - weights) +
                            downbeat_act[:overlap_len] * weights
                        )
                        
                        if overlap_end < start_frame + chunk_len:
                            beat_activation[overlap_end:start_frame + chunk_len] = beat_act[overlap_len:]
                            downbeat_activation[overlap_end:start_frame + chunk_len] = downbeat_act[overlap_len:]
        else:
            # Process whole spectrogram
            with torch.no_grad():
                model_input = torch.from_numpy(demixed_spec).float().unsqueeze(0)
                
                # Add context padding
                batch, instr, time, mel_bins = model_input.shape
                context_frames = 32
                padding = torch.zeros((batch, instr, context_frames, mel_bins))
                model_input = torch.cat([padding, model_input], dim=2)
                
                model_input = model_input.to(self.device)
                activation, _ = self.model(model_input)
                
                beat_activation = torch.sigmoid(activation[0, :, 0]).cpu().numpy()[context_frames:]
                downbeat_activation = torch.sigmoid(activation[0, :, 1]).cpu().numpy()[context_frames:]
        
        return beat_activation, downbeat_activation
    
    def decode_beats(self, beat_activation: np.ndarray, downbeat_activation: np.ndarray) -> tuple:
        """Decode beat and downbeat timestamps using DBN"""
        # Decode beats
        beat_times = self.beat_tracker(beat_activation)
        
        # Decode downbeats
        combined_act = np.concatenate((
            np.maximum(beat_activation - downbeat_activation, np.zeros(beat_activation.shape))[:, np.newaxis],
            downbeat_activation[:, np.newaxis]
        ), axis=-1)
        
        downbeat_pred = self.downbeat_tracker(combined_act)
        downbeat_times = downbeat_pred[downbeat_pred[:, 1] == 1][:, 0]
        
        # Fallback if too few downbeats
        if len(downbeat_times) < 10:
            downbeat_times = beat_times[::4]
        
        return beat_times, downbeat_times
    
    def predict(
        self,
        audio: CogPath = Input(description="Audio file for beat tracking"),
        return_audio_with_clicks: bool = Input(
            description="Return audio file with beat/downbeat clicks overlaid",
            default=False
        ),
    ) -> Dict[str, Any]:
        """
        Run beat and downbeat tracking on an audio file.
        
        Returns JSON with beat timestamps, downbeat timestamps with measure numbers,
        BPM information, and optionally an audio file with clicks.
        """
        print(f"Processing audio file: {audio}")
        
        # Step 1: Demix and extract spectrogram
        print("Demixing audio and extracting spectrograms...")
        demixed_spec = self.demix_and_extract_spectrogram(str(audio))
        
        # Step 2: Run inference
        print("Running beat tracking inference...")
        beat_activation, downbeat_activation = self.run_inference(demixed_spec)
        
        # Step 3: Decode beats
        print("Decoding beat and downbeat timestamps...")
        beat_times, downbeat_times = self.decode_beats(beat_activation, downbeat_activation)
        
        # Step 4: Calculate BPM
        bpm = None
        if len(beat_times) >= 2:
            beat_intervals = np.diff(beat_times)
            bpm = float(np.median(60.0 / beat_intervals))
        
        # Step 5: Assign measure numbers to downbeats
        downbeats_with_measures = [
            {"time": float(time), "measure": i + 1}
            for i, time in enumerate(downbeat_times)
        ]
        
        # Step 6: Detect time signature
        time_signature = 4  # Default
        if len(downbeat_times) >= 2:
            measure_lengths = []
            for j in range(len(downbeat_times) - 1):
                beats_in_measure = len([b for b in beat_times
                                       if downbeat_times[j] <= b < downbeat_times[j+1]])
                if beats_in_measure > 0:
                    measure_lengths.append(beats_in_measure)
            
            if measure_lengths:
                from collections import Counter
                time_signature = Counter(measure_lengths).most_common(1)[0][0]
        
        # Prepare output
        output = {
            "beats": [float(t) for t in beat_times],
            "downbeats": downbeats_with_measures,
            "bpm": bpm,
            "time_signature": f"{time_signature}/4",
            "num_beats": len(beat_times),
            "num_measures": len(downbeat_times),
        }
        
        # Optionally create audio with clicks
        if return_audio_with_clicks:
            print("Creating audio with click track...")
            audio_data, sr = librosa.load(str(audio), sr=None)
            
            beats_click = librosa.clicks(
                times=beat_times,
                sr=sr,
                click_freq=1000.0,
                click_duration=0.1,
                length=len(audio_data)
            )
            downbeats_click = librosa.clicks(
                times=downbeat_times,
                sr=sr,
                click_freq=1500.0,
                click_duration=0.15,
                length=len(audio_data)
            )
            
            output_audio = 0.6 * audio_data + 0.25 * beats_click + 0.25 * downbeats_click
            
            # Save to temporary file
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
                sf.write(f.name, output_audio, sr)
                output["audio_with_clicks"] = CogPath(f.name)
        
        print("Beat tracking complete!")
        return output
