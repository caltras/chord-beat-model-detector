# Deployment Notes

## Simplified Version (Current)

To avoid dependency conflicts with Spleeter (which requires TensorFlow and has strict librosa version requirements), this deployment uses a **simplified single-channel approach**:

- **No audio demixing**: Uses the full mix audio instead of separating into 5 stems
- **Single spectrogram**: Computes one mel-spectrogram and repeats it 5 times for model compatibility
- **Faster build**: Avoids TensorFlow and Spleeter installation (saves ~2GB and build time)
- **Good accuracy**: Still provides good beat tracking results, though slightly less accurate than with demixing

## Full Version with Demixing (Optional Future Enhancement)

For maximum accuracy, you can add Spleeter demixing later by:

1. Using a separate Docker image with TensorFlow pre-installed
2. Or using Spleeter 2.4.0+ when it's released with updated dependencies
3. Or using an alternative demixing tool like Demucs

The model architecture supports both approaches - just modify the `demix_and_extract_spectrogram()` method in `predict.py`.

## Current Configuration

- **Python**: 3.9
- **PyTorch**: 2.0.1 with CUDA 11.8
- **librosa**: 0.10.1
- **madmom**: Latest from source
- **No Spleeter**: Removed to avoid dependency conflicts

## Build Command

```bash
cog build --no-cache
```

The `--no-cache` flag ensures a fresh build without using cached layers.
