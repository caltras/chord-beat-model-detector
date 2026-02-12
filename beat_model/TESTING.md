# Testing Guide for Beat-Transformer

## Quick Test

You have two options to test the Beat-Transformer model:

### Option 1: Bash Script (Recommended)

```bash
cd "/Users/claudiotraspadinioliveira/Documents/projects/AI Models/replicate/Beat-Transformer"
./test_beat_tracking.sh
```

### Option 2: Python Script

```bash
cd "/Users/claudiotraspadinioliveira/Documents/projects/AI Models/replicate/Beat-Transformer"
python3 test_beat_tracking.py
```

### Option 3: Direct Command

```bash
cd "/Users/claudiotraspadinioliveira/Documents/projects/AI Models/replicate/Beat-Transformer"
cog predict -i "audio=@/Users/claudiotraspadinioliveira/Documents/Musicas/Repertorio/15. A Cruz Sagrada.mp3"
```

**Note**: When using filenames with spaces, you must quote the entire input parameter.

## Test Audio File

The test scripts use:
- **File**: `15. A Cruz Sagrada.mp3`
- **Path**: `/Users/claudiotraspadinioliveira/Documents/Musicas/Repertorio/`

## Customizing the Test

To test with a different audio file, edit either:
- `test_beat_tracking.sh` (line 6)
- `test_beat_tracking.py` (line 10)

Change the `AUDIO_FILE` variable to your desired file path.

## Expected Output

The model will output JSON with:
```json
{
  "beats": [0.65, 1.12, 1.58, ...],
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

## First Time Setup

If you haven't built the Docker image yet:

```bash
cd "/Users/claudiotraspadinioliveira/Documents/projects/AI Models/replicate/Beat-Transformer"
cog build
```

This will take several minutes to install all dependencies.

## Troubleshooting

### Error: "cog: command not found"
Install Cog:
```bash
sudo curl -o /usr/local/bin/cog -L https://github.com/replicate/cog/releases/latest/download/cog_`uname -s`_`uname -m`
sudo chmod +x /usr/local/bin/cog
```

### Error: "Audio file not found"
Check that the file path is correct and the file exists.

### Error: "Docker is not running"
Start Docker Desktop before running the test.
