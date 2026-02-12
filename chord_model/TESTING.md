# Testing Chord-CNN-LSTM

Two test scripts are available for testing the Chord-CNN-LSTM model:

## Bash Script (test_chord_recognition.sh)

Simple bash script for quick testing:

```bash
# Test with default audio file
./test_chord_recognition.sh

# Test with custom audio file
./test_chord_recognition.sh "/path/to/your/audio.mp3"

# Test with different chord vocabulary
./test_chord_recognition.sh "/path/to/your/audio.mp3" "ismir2017"

# Test with LAB file output
./test_chord_recognition.sh "/path/to/your/audio.mp3" "submission" "true"
```

## Python Script (test_chord_recognition.py)

Python script with formatted output and JSON parsing:

```bash
# Test with default audio file
python3 test_chord_recognition.py

# Test with custom audio file
python3 test_chord_recognition.py "/path/to/your/audio.mp3"

# Test with different chord vocabulary
python3 test_chord_recognition.py "/path/to/your/audio.mp3" "ismir2017"

# Test with LAB file output
python3 test_chord_recognition.py "/path/to/your/audio.mp3" "submission" "true"
```

## Chord Vocabulary Options

- **submission** (default): Recommended for most music
- **ismir2017**: Simplified vocabulary with basic chords
- **full**: Complete vocabulary (very large)
- **extended**: Extended vocabulary with additional chord types

## Example Output

The scripts will show:
- Number of chord segments detected
- Number of unique chords
- Audio duration
- First 10 chord segments with timestamps
- Any warnings (e.g., if only "N" chords detected)
