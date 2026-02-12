#!/bin/bash

# Create venv if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
else
    echo "Virtual environment already exists."
fi

# Define paths to venv executables
PIP="./venv/bin/pip"
PYTHON="./venv/bin/python3"

# Ensure pip is up to date
$PIP install --upgrade pip setuptools wheel

# System dependencies for Mac
if [[ "$OSTYPE" == "darwin"* ]] && command -v brew &> /dev/null; then
    echo "Checking/Installing libsndfile..."
    if ! brew list libsndfile &>/dev/null; then
        brew install libsndfile
    else
        echo "libsndfile already installed."
    fi
fi

echo "Installing build prerequisites..."
$PIP install Cython numpy

echo "Installing madmom from source (git)..."
# Using --no-build-isolation to ensure it uses the numpy/cython we just installed
$PIP install --no-build-isolation git+https://github.com/CPJKU/madmom.git

echo "Installing demucs from local source (patched)..."
$PIP install -e ./demucs_source

echo "Installing remaining dependencies..."
# We explicitly ignore madmom and demucs lines in requirements.txt
grep -v "madmom" requirements.txt | grep -v "demucs" > requirements_temp.txt
$PIP install -r requirements_temp.txt
rm requirements_temp.txt

echo "Setup complete!"
echo ""
echo "To run the local test, use:"
echo "./venv/bin/python3 run_local.py <AUDIO_URL>"
