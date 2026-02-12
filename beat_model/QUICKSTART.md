# Quick Start Guide

## Testing Locally (Recommended First Step)

Before deploying to Replicate, test the configuration locally:

### 1. Install Cog

```bash
# macOS/Linux
sudo curl -o /usr/local/bin/cog -L https://github.com/replicate/cog/releases/latest/download/cog_`uname -s`_`uname -m`
sudo chmod +x /usr/local/bin/cog
```

### 2. Navigate to the Beat-Transformer directory

```bash
cd "/Users/claudiotraspadinioliveira/Documents/projects/AI Models/replicate/Beat-Transformer"
```

### 3. Build the Docker image

```bash
cog build
```

This will take several minutes as it installs all dependencies.

### 4. Test with a sample audio file

```bash
# Basic prediction
cog predict -i audio=@path/to/your/audio.mp3

# With click track output
cog predict -i audio=@path/to/your/audio.mp3 -i return_audio_with_clicks=true
```

## Deploying to Replicate

See [REPLICATE_DEPLOYMENT.md](REPLICATE_DEPLOYMENT.md) for full deployment instructions.

Quick steps:
1. Create a model on [replicate.com/create](https://replicate.com/create)
2. Authenticate: `cog login`
3. Push: `cog push r8.im/your-username/beat-transformer`

## Files Created

- **`cog.yaml`**: Environment configuration
- **`predict.py`**: Model predictor class
- **`requirements.txt`**: Python dependencies reference
- **`.dockerignore`**: Files to exclude from Docker image
- **`REPLICATE_DEPLOYMENT.md`**: Full deployment guide
- **`QUICKSTART.md`**: This file

## Expected Output Format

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
