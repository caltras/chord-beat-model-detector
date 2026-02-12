#!/bin/bash

# Test script for Beat-Transformer with Cog
# This script tests the model with a sample audio file

# Audio file to test
AUDIO_FILE="/Users/claudiotraspadinioliveira/Documents/Musicas/Repertorio/15. A Cruz Sagrada.mp3"

# Check if audio file exists
if [ ! -f "$AUDIO_FILE" ]; then
    echo "Error: Audio file not found: $AUDIO_FILE"
    exit 1
fi

echo "Testing Beat-Transformer with Cog..."
echo "Audio file: $AUDIO_FILE"
echo ""

# Navigate to Beat-Transformer directory
cd "/Users/claudiotraspadinioliveira/Documents/projects/AI Models/replicate/Beat-Transformer"

# Run prediction
echo "Running prediction..."
cog predict -i audio="@$AUDIO_FILE"

echo ""
echo "Test complete!"
