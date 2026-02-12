#!/bin/bash

# System dependencies for Mac
if [[ "$OSTYPE" == "darwin"* ]] && command -v brew &> /dev/null; then
    echo "Checking/Installing libsndfile..."
    brew install libsndfile
fi

echo "Installing build prerequisites..."
pip install --upgrade pip setuptools wheel Cython numpy

echo "Installing madmom from source (git)..."
# Using --no-build-isolation to ensure it uses the numpy/cython we just installed
pip install --no-build-isolation git+https://github.com/CPJKU/madmom.git

echo "Installing remaining dependencies..."
# We explicitly ignore madmom lines in requirements.txt during this step to avoid version conflicts/reinstall issues
grep -v "madmom" requirements.txt > requirements_no_madmom.temp
pip install -r requirements_no_madmom.temp
rm requirements_no_madmom.temp

echo "Setup complete!"
