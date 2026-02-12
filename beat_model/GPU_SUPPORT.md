# GPU Support Guide

## Current Situation

You're seeing: `Missing device driver, re-trying without GPU`

This is **normal on macOS** - Docker on Mac doesn't support NVIDIA CUDA GPUs.

## Your Options

### ✅ Option 1: Continue with CPU (Easiest)

The model works on CPU, just slower:
- **Speed**: 2-5 minutes per song (vs 10-30 seconds on GPU)
- **No changes needed**: Already configured to fall back to CPU
- **Good for testing**: Verify the model works before deploying

**To test:** Just run the script again and let it complete (don't press Ctrl+C):

```bash
./test_beat_tracking.sh
```

---

### 🚀 Option 2: Deploy to Replicate (Recommended for Production)

Get GPU acceleration by deploying to Replicate:

```bash
# Login to Replicate
cog login

# Push to Replicate (runs on GPU automatically)
cog push r8.im/your-username/beat-transformer
```

**Benefits:**
- ⚡ Fast GPU inference (T4, A100, etc.)
- 🌐 REST API endpoint
- 📊 Usage tracking and billing
- 🔄 Auto-scaling

---

### 🍎 Option 3: Use Mac GPU (MPS) - Advanced

macOS has Metal Performance Shaders for GPU acceleration. Requires code changes:

**1. Update `predict.py` setup method:**

```python
def setup(self):
    """Load the model into memory"""
    print("Loading Beat-Transformer model...")
    
    # Set device - prefer MPS (Mac GPU) over CPU
    if torch.backends.mps.is_available():
        self.device = torch.device("mps")
        print("Using device: mps (Mac GPU)")
    elif torch.cuda.is_available():
        self.device = torch.device("cuda")
        print("Using device: cuda")
    else:
        self.device = torch.device("cpu")
        print("Using device: cpu")
    
    # ... rest of setup code
```

**2. Update `cog.yaml`:**

```yaml
build:
  gpu: false  # Change to false for Mac
  python_version: "3.9"
  # ... rest of config
```

**3. Rebuild:**

```bash
cog build
./test_beat_tracking.sh
```

**Note:** MPS support in PyTorch can be unstable. CPU is more reliable for local testing.

---

## Recommendation

**For local testing:** Use CPU (Option 1)
- Verify the model works
- Test with a few songs
- No changes needed

**For production:** Deploy to Replicate (Option 2)
- Fast GPU inference
- Scalable API
- Pay per use

## What Happened in Your Test

The model was actually working! You interrupted it with Ctrl+C:

```
Loading Beat-Transformer model...
Using device: cpu
Model loaded successfully!
Running prediction...
Processing audio file: /tmp/tmp_fxu5_m_file.mp3
Demixing audio and extracting spectrograms...
Running beat tracking inference...
^C  ← You pressed Ctrl+C here
```

It was in the middle of processing. Let it run to completion next time!

## Quick Test (CPU)

```bash
cd "/Users/claudiotraspadinioliveira/Documents/projects/AI Models/replicate/Beat-Transformer"
./test_beat_tracking.sh

# Wait 2-5 minutes for it to complete
# Don't press Ctrl+C!
```
