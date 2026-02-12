# Beat-Transformer Replicate Deployment Guide

This guide explains how to deploy the Beat-Transformer model to Replicate.com using Cog.

## Prerequisites

1. **Docker**: Install Docker Desktop from [docker.com](https://www.docker.com/products/docker-desktop)
2. **Cog**: Install Cog by running:
   ```bash
   sudo curl -o /usr/local/bin/cog -L https://github.com/replicate/cog/releases/latest/download/cog_`uname -s`_`uname -m`
   sudo chmod +x /usr/local/bin/cog
   ```
3. **Replicate Account**: Sign up at [replicate.com](https://replicate.com)

## Project Structure

The deployment uses these key files:

- **`cog.yaml`**: Defines the runtime environment (Python version, dependencies, GPU requirements)
- **`predict.py`**: Contains the `Predictor` class that wraps the Beat-Transformer model
- **`checkpoint/fold_4_trf_param.pt`**: Pre-trained model weights
- **`code/`**: Model architecture files (DilatedTransformer.py, etc.)

## Local Testing

Before deploying to Replicate, test the model locally:

### 1. Build the Docker image

```bash
cd "/Users/claudiotraspadinioliveira/Documents/projects/AI Models/replicate/Beat-Transformer"
cog build
```

This will:
- Create a Docker image with all dependencies
- Install PyTorch with CUDA support
- Install Spleeter, madmom, and other requirements
- Load the model checkpoint

### 2. Test with a sample audio file

```bash
cog predict -i audio=@path/to/your/audio.mp3
```

Example output:
```json
{
  "beats": [0.65, 1.12, 1.58, 2.05, ...],
  "downbeats": [
    {"time": 0.65, "measure": 1},
    {"time": 2.58, "measure": 2},
    ...
  ],
  "bpm": 120.5,
  "time_signature": "4/4",
  "num_beats": 245,
  "num_measures": 61
}
```

### 3. Test with click track output

```bash
cog predict -i audio=@path/to/your/audio.mp3 -i return_audio_with_clicks=true
```

This will also generate an audio file with beat and downbeat clicks overlaid.

## Deploying to Replicate

### 1. Create a model on Replicate

1. Go to [replicate.com/create](https://replicate.com/create)
2. Choose a model name (e.g., `beat-transformer`)
3. Select visibility (public or private)
4. Choose hardware: **GPU** (required for this model)

### 2. Authenticate Cog with Replicate

```bash
cog login
```

This will open a browser window to authenticate.

### 3. Push the model to Replicate

```bash
cog push r8.im/your-username/beat-transformer
```

Replace `your-username` with your Replicate username.

This process will:
- Build the Docker image
- Upload the image to Replicate's registry
- Create a versioned deployment
- Generate an API endpoint

### 4. Use the deployed model

Once deployed, you can use the model via:

**Web Interface**: Visit your model page on Replicate

**API**: Use the Replicate API client
```python
import replicate

output = replicate.run(
    "your-username/beat-transformer:latest",
    input={"audio": open("song.mp3", "rb")}
)

print(f"BPM: {output['bpm']}")
print(f"Time signature: {output['time_signature']}")
print(f"Detected {output['num_beats']} beats in {output['num_measures']} measures")
```

**cURL**:
```bash
curl -s -X POST \
  -H "Authorization: Token $REPLICATE_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "version": "...",
    "input": {
      "audio": "https://example.com/audio.mp3"
    }
  }' \
  https://api.replicate.com/v1/predictions
```

## Model Inputs

- **`audio`** (required): Audio file in any common format (MP3, WAV, FLAC, etc.)
- **`return_audio_with_clicks`** (optional, default: false): Whether to return an audio file with beat/downbeat clicks overlaid

## Model Outputs

The model returns a JSON object with:

- **`beats`**: Array of beat timestamps in seconds
- **`downbeats`**: Array of objects with downbeat timestamps and measure numbers
- **`bpm`**: Estimated tempo in beats per minute
- **`time_signature`**: Detected time signature (e.g., "4/4", "3/4")
- **`num_beats`**: Total number of beats detected
- **`num_measures`**: Total number of measures detected
- **`audio_with_clicks`** (optional): Audio file with clicks, if requested

## Performance Notes

- **Processing time**: Approximately 10-30 seconds for a 3-minute song on GPU
- **Audio length**: The model can handle audio of any length (automatically chunked for long files)
- **GPU requirement**: This model requires GPU acceleration for efficient inference
- **Cost**: Replicate charges based on GPU compute time (typically $0.00055/second on T4 GPU)

## Troubleshooting

### Build fails with dependency errors

Make sure Docker has enough memory allocated (at least 4GB). Check Docker Desktop settings.

### Model predictions are slow

Ensure you selected GPU hardware when creating the model on Replicate. CPU inference is significantly slower.

### Audio demixing fails

The model uses Spleeter for audio demixing, which requires the audio to be in a supported format. Try converting your audio to WAV or MP3 first.

### Out of memory errors

For very long audio files (>10 minutes), the model automatically chunks the processing. If you still encounter memory issues, try processing shorter segments.

## Citation

If you use this model in your research, please cite:

```bibtex
@inproceedings{zhao2022beat,
  title={Beat Transformer: Demixed Beat and Downbeat Tracking with Dilated Self-Attention},
  author={Zhao, Jingwei and Xia, Gus and Meseguer-Brocal, Gabriel and Hennequin, Romain},
  booktitle={Proceedings of the 23rd International Society for Music Information Retrieval Conference},
  year={2022}
}
```

## Support

For issues with the Beat-Transformer model itself, see the [original repository](https://github.com/zhaojw1998/Beat-Transformer).

For Replicate deployment issues, see the [Cog documentation](https://github.com/replicate/cog).
