"""
Cog Predictor for Chord-CNN-LSTM model on Replicate.
Performs automatic chord recognition on audio files.
"""
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

# Add current directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
import librosa

from cog import BasePredictor, Input, Path as CogPath

# Import Chord-CNN-LSTM modules
from chordnet_ismir_naive import ChordNet
from mir.nn.train import NetworkInterface
from extractors.cqt import CQTV2
from mir import io, DataEntry
from extractors.xhmm_ismir import XHMMDecoder
from io_new.chordlab_io import ChordLabIO
from settings import DEFAULT_SR, DEFAULT_HOP_LENGTH


class Predictor(BasePredictor):
    """Chord-CNN-LSTM predictor for Replicate"""
    
    def setup(self):
        """Load the model into memory"""
        print("Loading Chord-CNN-LSTM model...")
        
        # Set device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Get the absolute path to the current directory
        self.current_dir = Path(__file__).parent
        
        # Load all 5 model checkpoints
        self.models = []
        self.model_names = [
            self.current_dir / 'cache_data' / f'joint_chord_net_ismir_naive_v1.0_reweight(0.0,10.0)_s{i}.best'
            for i in range(5)
        ]
        
        for model_path in self.model_names:
            try:
                net = NetworkInterface(ChordNet(None), str(model_path), load_checkpoint=False)
                # NetworkInterface already loads the model to the correct device
                self.models.append(net)
                print(f"Loaded model: {model_path.name}")
            except Exception as e:
                print(f"Warning: Failed to load model {model_path}: {e}")
        
        # Force CPU execution to avoid potential GPU issues with InstanceNorm/Small Batch
        # Local tests confirmed that Linear CQT works fine on CPU even with high amplitude
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        
        # Initialize ChordNet models
        self.models = []
        for i in range(5):
            # Load model
            trainer = NetworkInterface(ChordNet(None), 
                                     f'joint_chord_net_ismir_naive_v1.0_reweight(0.0,10.0)_s{i}.best', 
                                     load_checkpoint=True,
                                     load_path='cache_data')
            self.models.append(trainer)
            print(f"Loaded model {i+1}/5")
        
        # Load HMM decoders
        self.hmm_decoders = {}
        for vocab in ['submission', 'ismir2017', 'full', 'extended']:
            template_file = self.current_dir / 'data' / f'{vocab}_chord_list.txt'
            if template_file.exists():
                try:
                    self.hmm_decoders[vocab] = XHMMDecoder(template_file=str(template_file))
                    print(f"Loaded HMM decoder for '{vocab}' vocabulary")
                except Exception as e:
                    print(f"Warning: Failed to load HMM decoder for '{vocab}': {e}")
        
        if not self.hmm_decoders:
            raise Exception("Failed to load any HMM decoders!")
        
        print("Model setup complete!")
    
    def extract_features(self, audio_path: str) -> tuple:
        """Extract CQT features from audio file"""
        # Create a DataEntry object
        entry = DataEntry()
        entry.prop.set('sr', DEFAULT_SR)
        entry.prop.set('hop_length', DEFAULT_HOP_LENGTH)
        
        # Load the audio file
        try:
            entry.append_file(audio_path, io.MusicIO, 'music')
            print("Audio loaded using entry.append_file")
        except Exception as e:
            print(f"Loading audio with entry.append_file failed: {e}")
            print(f"Falling back to librosa...")
            # Fallback to librosa
            y, sr = librosa.load(audio_path, sr=DEFAULT_SR)
            entry.music = y
            entry.prop.set('sr', sr)
            print("Audio loaded using librosa fallback")
        
        # Check audio stats
        if hasattr(entry, 'music') and entry.music is not None:
            music_data = entry.music
            print(f"Audio loaded: length={len(music_data)}, sr={entry.prop.sr}")
            print(f"Audio stats: min={np.min(music_data):.6f}, max={np.max(music_data):.6f}, mean={np.mean(music_data):.6f}, std={np.std(music_data):.6f}")
            if np.max(np.abs(music_data)) < 1e-6:
                print("WARNING: Audio signal appears to be silent!")
        else:
            print("ERROR: entry.music is None or missing!")

        # Extract CQT features
        print("Extracting CQT features with CQTV2...")
        try:
            entry.append_extractor(CQTV2, 'cqt')
            cqt = entry.cqt
            
            # Reverted to Linear CQT (Local CPU test worked with Linear)
            
            print(f"CQT features extracted: shape={cqt.shape}, dtype={cqt.dtype}")
            print(f"CQT stats: min={np.min(cqt):.6f}, max={np.max(cqt):.6f}, mean={np.mean(cqt):.6f}")
            
            if np.sum(cqt) < 1e-6:
                print("WARNING: CQT features appear to be empty/silent!")
        except Exception as e:
            print(f"Error extracting CQT features: {e}")
            raise
        
        return entry, cqt
    
    def run_inference(self, cqt_features: np.ndarray) -> List[np.ndarray]:
        """Run inference with all models and average predictions"""
        probs = []
        
        for i, model in enumerate(self.models):
            try:
                model_probs = model.inference(cqt_features)
                probs.append(model_probs)
                
                # Debug stats for first model
                if i == 0:
                    print(f"Model 0 output stats:")
                    print(f"  Triad probs shape: {model_probs[0].shape}")
                    print(f"  Triad probs mean: {np.mean(model_probs[0]):.6f}")
                    top_triad = np.argmax(model_probs[0][0])
                    print(f"  First frame top triad index: {top_triad} (val={model_probs[0][0][top_triad]:.6f})")
                    print(f"  First frame 'N' (idx 0) val: {model_probs[0][0][0]:.6f}")
                    
            except Exception as e:
                print(f"Warning: Model inference failed: {e}")
                continue
        
        if not probs:
            raise Exception("All models failed to run inference")
        
        # Average the probabilities from all models
        averaged_probs = [np.mean([p[i] for p in probs], axis=0) for i in range(len(probs[0]))]
        
        return averaged_probs
    
    def decode_chords(self, entry: DataEntry, probs: List[np.ndarray], chord_vocabulary: str) -> List:
        """Decode chord sequence using HMM"""
        hmm = self.hmm_decoders.get(chord_vocabulary)
        if not hmm:
            raise ValueError(f"Unknown chord vocabulary: {chord_vocabulary}")
        
        chordlab = hmm.decode_to_chordlab(entry, probs, False)
        return chordlab
    
    def chordlab_to_json(self, chordlab: List) -> List[Dict[str, Any]]:
        """Convert chordlab format to JSON-friendly format"""
        chord_segments = []
        
        for segment in chordlab:
            chord_segments.append({
                "start_time": float(segment[0]),
                "end_time": float(segment[1]),
                "chord": str(segment[2])
            })
        
        return chord_segments
    
    def predict(
        self,
        audio: CogPath = Input(description="Audio file for chord recognition (mp3, wav, flac, etc.)"),
        chord_vocabulary: str = Input(
            description="Chord vocabulary to use for recognition",
            choices=["submission", "ismir2017", "full", "extended"],
            default="submission"
        ),
        return_lab_file: bool = Input(
            description="Return a downloadable .lab file in addition to JSON output",
            default=False
        ),
    ) -> Dict[str, Any]:
        """
        Run automatic chord recognition on an audio file.
        
        Returns JSON with chord segments containing start time, end time, and chord label.
        Optionally returns a downloadable .lab file.
        """
        print(f"Processing audio file: {audio}")
        print(f"Using chord vocabulary: {chord_vocabulary}")
        
        # Step 1: Extract CQT features
        print("Extracting CQT features...")
        entry, cqt_features = self.extract_features(str(audio))
        
        audio_duration = len(entry.music) / entry.prop.sr
        print(f"Audio duration: {audio_duration:.2f} seconds")
        
        # Step 2: Run inference with all models
        print("Running chord recognition inference...")
        probs = self.run_inference(cqt_features)
        
        # Step 3: Decode chord sequence using HMM
        print("Decoding chord sequence...")
        chordlab = self.decode_chords(entry, probs, chord_vocabulary)
        
        # Step 4: Convert to JSON format
        chord_segments = self.chordlab_to_json(chordlab)
        
        # Calculate statistics
        unique_chords = set(seg["chord"] for seg in chord_segments)
        non_n_chords = [seg for seg in chord_segments if seg["chord"] != "N"]
        
        # Prepare output
        output = {
            "chord_segments": chord_segments,
            "num_segments": len(chord_segments),
            "num_unique_chords": len(unique_chords),
            "audio_duration": float(audio_duration),
            "chord_vocabulary": chord_vocabulary,
        }
        
        # Add warning if only N chords detected
        if not non_n_chords:
            output["warning"] = "Only 'N' (no chord) segments detected. The audio may not contain clear harmonic content."
        
        # Step 5: Optionally create .lab file
        if return_lab_file:
            print("Creating .lab file...")
            with tempfile.NamedTemporaryFile(mode='w', suffix='.lab', delete=False) as f:
                # Save using the existing ChordLabIO
                entry.append_data(chordlab, ChordLabIO, 'chord')
                entry.save('chord', f.name)
                output["lab_file"] = CogPath(f.name)
        
        print(f"Chord recognition complete! Detected {len(chord_segments)} segments with {len(unique_chords)} unique chords.")
        return output
