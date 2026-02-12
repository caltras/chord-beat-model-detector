#!/bin/bash

# Test script for Chord-CNN-LSTM model
# Usage: ./test_chord_recognition.sh <audio_file> [chord_vocabulary] [return_lab_file]

# Default values
AUDIO_FILE="${1:-/Users/claudiotraspadinioliveira/Documents/Musicas/Repertorio/15. A Cruz Sagrada.mp3}"
CHORD_VOCAB="${2:-submission}"
RETURN_LAB="${3:-false}"

echo "Testing Chord-CNN-LSTM model..."
echo "Audio file: $AUDIO_FILE"
echo "Chord vocabulary: $CHORD_VOCAB"
echo "Return LAB file: $RETURN_LAB"
echo ""

# Check if audio file exists
if [ ! -f "$AUDIO_FILE" ]; then
    echo "Error: Audio file not found: $AUDIO_FILE"
    exit 1
fi

# Run cog predict
cog predict \
    -i audio="@$AUDIO_FILE" \
    -i chord_vocabulary="$CHORD_VOCAB" \
    -i return_lab_file="$RETURN_LAB"

echo ""
echo "Test complete!"
