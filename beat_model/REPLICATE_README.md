# Beat-Transformer - Replicate Deployment

Beat-Transformer is now configured for deployment on Replicate.com! 🎵

## Quick Start

### Test Locally

```bash
cd "/Users/claudiotraspadinioliveira/Documents/projects/AI Models/replicate/Beat-Transformer"

# Build the Docker image
cog build

# Test with your audio file
cog predict -i audio=@path/to/your/song.mp3
```

### Deploy to Replicate

```bash
# Login to Replicate
cog login

# Push to Replicate
cog push r8.im/your-username/beat-transformer
```

## What This Does

The Beat-Transformer model analyzes audio files and detects:
- **Beats**: Individual beat timestamps
- **Downbeats**: Measure boundaries with measure numbers
- **BPM**: Tempo estimation
- **Time Signature**: Detected meter (e.g., 4/4, 3/4)

## Example Output

```json
{
  "beats": [0.65, 1.12, 1.58, 2.05, ...],
  "downbeats": [
    {"time": 0.65, "measure": 1},
    {"time": 2.58, "measure": 2}
  ],
  "bpm": 120.5,
  "time_signature": "4/4",
  "num_beats": 245,
  "num_measures": 61
}
```

## Documentation

- **[QUICKSTART.md](QUICKSTART.md)** - Quick reference for testing and deployment
- **[REPLICATE_DEPLOYMENT.md](REPLICATE_DEPLOYMENT.md)** - Complete deployment guide with API examples
- **[README.md](README.md)** - Original Beat-Transformer documentation

## Configuration Files

- **`cog.yaml`** - Runtime environment (Python 3.9, PyTorch, dependencies)
- **`predict.py`** - Cog predictor class wrapping the model
- **`requirements.txt`** - Python dependencies reference
- **`.dockerignore`** - Files excluded from Docker image

## Model Details

- **Architecture**: 9-layer dilated transformer with demixed spectrograms
- **Input**: Audio files (MP3, WAV, FLAC, etc.)
- **Processing**: Automatic chunking for long audio files
- **Hardware**: Requires GPU for efficient inference

## Citation

```bibtex
@inproceedings{zhao2022beat,
  title={Beat Transformer: Demixed Beat and Downbeat Tracking with Dilated Self-Attention},
  author={Zhao, Jingwei and Xia, Gus and Meseguer-Brocal, Gabriel and Hennequin, Romain},
  booktitle={Proceedings of the 23rd International Society for Music Information Retrieval Conference},
  year={2022}
}
```

---

**Ready to deploy!** Follow the Quick Start guide above to test locally and push to Replicate.
