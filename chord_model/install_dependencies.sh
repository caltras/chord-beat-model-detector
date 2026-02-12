#!/bin/bash

# Install dependencies for running Chord-CNN-LSTM locally
# This installs the same packages used in the Docker container

echo "Installing Chord-CNN-LSTM dependencies..."
echo "This may take a few minutes..."
echo ""

# Install PyTorch for CPU (Mac doesn't support CUDA)
echo "Installing PyTorch (CPU version for Mac)..."
pip install torch==1.13.1

# Install other dependencies
echo "Installing other dependencies..."
pip install numpy==1.23.5
pip install librosa==0.9.2
pip install pretty_midi==0.2.10
pip install h5py==3.7.0
pip install matplotlib==3.6.2
pip install mir_eval==0.7
pip install pydub==0.25.1
pip install joblib==1.2.0
pip install jams==0.3.4
pip install pumpp==0.6.0
pip install scikit_learn==1.1.3
pip install soundfile==0.11.0

echo ""
echo "✅ Installation complete!"
echo ""
echo "You can now run:"
echo "  python run_chord_recognition.py \"your_audio_file.mp3\""
