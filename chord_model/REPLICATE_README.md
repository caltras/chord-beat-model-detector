# Chord-CNN-LSTM: Automatic Chord Recognition

This model performs automatic chord recognition on audio files using a CNN-LSTM architecture with HMM decoding, based on the ISMIR 2019 paper ["Large-Vocabulary Chord Transcription via Chord Structure Decomposition"](https://archives.ismir.net/ismir2019/paper/000078.pdf).

## Model Description

The Chord-CNN-LSTM model uses:
- **CNN Feature Extraction**: Extracts musical features from Constant-Q Transform (CQT) spectrograms
- **LSTM Temporal Modeling**: Captures temporal dependencies in chord progressions
- **HMM Decoding**: Ensures musically coherent chord sequences
- **Ensemble Prediction**: Averages predictions from 5 trained models for robustness

The model can recognize a large vocabulary of chords including triads, seventh chords, and extended harmonies.

## Input Parameters

### `audio` (required)
- **Type**: Audio file
- **Formats**: mp3, wav, flac, ogg, m4a, and other common audio formats
- **Description**: The audio file to analyze for chord recognition

### `chord_vocabulary` (optional)
- **Type**: String
- **Default**: `"submission"`
- **Choices**: `"submission"`, `"ismir2017"`, `"full"`, `"extended"`
- **Description**: The chord vocabulary to use for recognition

**Vocabulary Options:**
- **`submission`** (recommended): Balanced vocabulary used in the ISMIR 2019 paper submission. Good for most music.
- **`ismir2017`**: Simplified vocabulary used in MIREX competitions. Recognizes basic triads and seventh chords.
- **`full`**: Complete vocabulary from the MARL dataset. Very large, may produce overly complex chord labels.
- **`extended`**: Extended vocabulary with additional chord types.

### `return_lab_file` (optional)
- **Type**: Boolean
- **Default**: `false`
- **Description**: If true, returns a downloadable `.lab` file in addition to JSON output. The `.lab` file uses the standard chord annotation format (start_time end_time chord_label).

## Output Format

The model returns a JSON object with the following fields:

```json
{
  "chord_segments": [
    {
      "start_time": 0.0,
      "end_time": 2.5,
      "chord": "C:maj"
    },
    {
      "start_time": 2.5,
      "end_time": 5.0,
      "chord": "G:maj"
    }
  ],
  "num_segments": 120,
  "num_unique_chords": 15,
  "audio_duration": 180.5,
  "chord_vocabulary": "submission"
}
```

### Output Fields

- **`chord_segments`**: Array of chord segments, each containing:
  - `start_time`: Start time in seconds
  - `end_time`: End time in seconds
  - `chord`: Chord label (e.g., "C:maj", "A:min", "G:7", "N" for no chord)
  
- **`num_segments`**: Total number of chord segments detected
- **`num_unique_chords`**: Number of unique chord labels in the song
- **`audio_duration`**: Duration of the audio file in seconds
- **`chord_vocabulary`**: The vocabulary used for recognition
- **`warning`** (optional): Warning message if only "N" (no chord) segments are detected
- **`lab_file`** (optional): Path to downloadable `.lab` file (if `return_lab_file=true`)

## Chord Label Format

Chord labels follow the standard format: `root:quality/bass`

Examples:
- `C:maj` - C major triad
- `A:min` - A minor triad
- `G:7` - G dominant seventh
- `D:min7` - D minor seventh
- `F:maj/A` - F major with A in the bass (first inversion)
- `N` - No chord / silence

## Example Usage

### Basic Usage
```python
output = replicate.run(
    "your-username/chord-cnn-lstm",
    input={
        "audio": open("song.mp3", "rb")
    }
)

# Access chord segments
for segment in output["chord_segments"]:
    print(f"{segment['start_time']:.2f}s - {segment['end_time']:.2f}s: {segment['chord']}")
```

### With Custom Vocabulary
```python
output = replicate.run(
    "your-username/chord-cnn-lstm",
    input={
        "audio": open("song.mp3", "rb"),
        "chord_vocabulary": "ismir2017"
    }
)
```

### With LAB File Output
```python
output = replicate.run(
    "your-username/chord-cnn-lstm",
    input={
        "audio": open("song.mp3", "rb"),
        "return_lab_file": True
    }
)

# Download the .lab file
lab_file_url = output["lab_file"]
```

## Performance Characteristics

- **Processing Speed**: Approximately 10-20x real-time on GPU (a 3-minute song processes in ~10-20 seconds)
- **GPU Memory**: ~2GB VRAM required
- **Accuracy**: State-of-the-art performance on standard chord recognition benchmarks

## Limitations

- The model works best on Western tonal music (pop, rock, jazz, classical)
- May struggle with:
  - Heavily distorted or noisy audio
  - Atonal or experimental music
  - Music with very sparse harmonic content
  - Non-Western musical traditions
- If the model returns only "N" (no chord) labels, the audio may not contain clear harmonic content

## Citation

If you use this model in your research, please cite:

```bibtex
@inproceedings{chen2019large,
  title={Large-Vocabulary Chord Transcription via Chord Structure Decomposition},
  author={Chen, Junyan and Xia, Gus and Xu, Weituo},
  booktitle={Proceedings of the International Society for Music Information Retrieval Conference (ISMIR)},
  year={2019}
}
```

## License

See the LICENSE file in the repository for details.
