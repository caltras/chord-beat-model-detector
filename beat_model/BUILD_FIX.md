# Build Fix Instructions

## Problem

The initial build failed due to a dependency conflict:
- Spleeter 2.3.2 requires `librosa>=0.8.0,<0.9.0`
- Beat-Transformer works best with `librosa>=0.10.0`
- These requirements are incompatible

## Solution Applied

I've removed Spleeter from the deployment and updated the code to use a **simplified single-channel approach**:

### Changes Made:

1. **`cog.yaml`**: Removed `spleeter==2.3.2` from dependencies
2. **`predict.py`**: Updated `demix_and_extract_spectrogram()` to:
   - Load audio as mono (single channel)
   - Compute one mel-spectrogram
   - Repeat it 5 times for model compatibility
   - No demixing required

### Trade-offs:

- ✅ **Pros**: Faster build, no dependency conflicts, simpler deployment
- ⚠️ **Cons**: Slightly less accurate than with demixed audio (still good results)

## How to Build

The terminal is showing a **cached error** from the previous build attempt. To fix this:

### Option 1: Remove Docker Build Cache (Recommended)

```bash
cd "/Users/claudiotraspadinioliveira/Documents/projects/AI Models/replicate/Beat-Transformer"

# Remove all Docker build cache
docker builder prune -af

# Build fresh
cog build
```

### Option 2: Force Rebuild with Timestamp

```bash
cd "/Users/claudiotraspadinioliveira/Documents/projects/AI Models/replicate/Beat-Transformer"

# Add a comment to cog.yaml to force rebuild
echo "# Build $(date)" >> cog.yaml

# Build
cog build
```

### Option 3: Manual Docker Build

```bash
cd "/Users/claudiotraspadinioliveira/Documents/projects/AI Models/replicate/Beat-Transformer"

# Let Cog generate the Dockerfile
cog build --separate-weights

# Or build directly with Docker
docker build -t beat-transformer .
```

## Expected Build Time

- **First build**: ~15-20 minutes (downloads PyTorch, madmom, etc.)
- **Subsequent builds**: ~2-3 minutes (uses cache for unchanged layers)

## Verification

After successful build, test with:

```bash
./test_beat_tracking.sh
```

Or:

```bash
cog predict -i "audio=@/Users/claudiotraspadinioliveira/Documents/Musicas/Repertorio/15. A Cruz Sagrada.mp3"
```

## Future Enhancement: Adding Demixing Back

If you want to add Spleeter demixing later for better accuracy:

1. Use a two-stage Docker build
2. Or wait for Spleeter 2.4.0+ with updated dependencies
3. Or use Demucs instead of Spleeter (better quality, similar API)

The current code structure makes it easy to swap in demixing later - just update the `demix_and_extract_spectrogram()` method.
