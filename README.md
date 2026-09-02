# Flash Attention 3 - Precompiled Wheel <img align="right" src="https://img.shields.io/github/downloads/aw920h/flash-attn-3-wheels/total?style=for-the-badge&logo=github&color=blue" alt="Downloads" />

This repository contains precompiled wheels for **Flash Attention 3**. You can install it directly via `pip` 

### Compatibility 
To use this wheel, your environment **must** match the exact specifications as mentioned in the release requirements.

> [!TIP]
> Some releases have manylinux fixed wheels too, look for wheel notes in the release

### How to Install
Download the `.whl` file from the assets, or install it directly via URL:

```bash
# Example pip install
pip install https://github.com/aw920h/flash-attn-3-wheels/releases/download/v3.0.0-torch2.9.1-cu128/flash_attn_3-3.0.0-cp39-abi3-linux_x86_64.whl

#Example manual install
pip install /path/to/directory/flash_attn_3-3.0.0-cp39-abi3-linux_x86_64.whl
```
**All** wheels have been compiled using official [flash- attention](https://github.com/Dao-AILab/flash-attention) base repo 

> [!NOTE]
> `cp39-aib3` tagged wheels for `pytorch 2.11` will fail to import on python versions `<3.10` , please use python version `>=3.10` for them.

### Example Usage
    
Example 1
```bash
import torch
# We import the raw C extension directly. 
try:
    import flash_attn_3._C as flash_attn_c
    print(" SUCCESS: The compiled C extension loaded.")
    print(f"Methods found in C extension: {dir(flash_attn_c)[:5]}...")
except ImportError as e:
    print(f" FAILURE: The C extension could not be loaded. Error: {e}")
```

Example 2
```bash
import torch
import sys

print(f"Python version: {sys.version}")
print(f"PyTorch version: {torch.version.cuda if torch.version.cuda else 'No CUDA'}")

try:
    from flash_attn_interface import flash_attn_func
    print("Import Successful")
except ImportError as e:
    print(f"Import Failed! Error: {e}")
    sys.exit(1)

# For wheels of Flash Attention 3 compiled for Hopper series GPU (sm_90)
if not torch.cuda.get_device_capability()[0] >= 9:
    print("Error: This version requires Hopper (H100/H200) GPU, get correct wheel if you are on Ampere or Blackwell GPU.")
    sys.exit(1)

# Test Data
batch, seqlen, nheads, d = 2, 128, 16, 64
q = torch.randn(batch, seqlen, nheads, d, device='cuda', dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(batch, seqlen, nheads, d, device='cuda', dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(batch, seqlen, nheads, d, device='cuda', dtype=torch.bfloat16, requires_grad=True)

try:
    # Run a simple forward pass
    out = flash_attn_func(q, k, v)
    print("Forward Pass Successful")
    
    # Run a backward pass (tests the BWD kernels)
    out.backward(torch.randn_like(out))
    print("Backward Pass Successful")
except Exception as e:
    print(f"Execution Failed! Error: {e}")
```
