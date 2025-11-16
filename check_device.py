#!/usr/bin/env python3
"""
Quick diagnostic script to check device detection.

Usage:
    uv run check_device.py
    # OR after pip install:
    check-device
"""

import platform
import torch


def main():
    """Main function for device detection diagnostic."""
    print("=" * 80)
    print("SYSTEM & DEVICE DETECTION")
    print("=" * 80)

    # System Information
    print("\n📋 System Information:")
    print(f"  OS: {platform.system()} {platform.release()}")
    print(f"  Platform: {platform.platform()}")
    print(f"  Processor: {platform.processor() or platform.machine()}")
    print(f"  Python: {platform.python_version()}")
    print(f"  PyTorch: {torch.__version__}")

    # Device Detection
    print("\n🔍 Device Detection:")

    # Check CUDA (NVIDIA GPUs)
    cuda_available = torch.cuda.is_available()
    print(f"  CUDA available: {cuda_available}")
    if cuda_available:
        print(f"    ✓ GPU: {torch.cuda.get_device_name(0)}")
        memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"    ✓ Memory: {memory_gb:.2f} GB")
        print(f"    ✓ CUDA Version: {torch.version.cuda}")

    # Check MPS (Apple Silicon)
    mps_available = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    print(f"  MPS available: {mps_available}")
    if mps_available:
        print(f"    ✓ Apple Silicon GPU (MPS) detected")
        if platform.system() == 'Darwin':
            print(f"    ✓ macOS Version: {platform.mac_ver()[0]}")

    # Selected Device
    print("\n✅ Selected Device:")
    if cuda_available:
        device = torch.device('cuda')
        print(f"  CUDA GPU will be used for training")
    elif mps_available:
        device = torch.device('mps')
        print(f"  Apple Silicon GPU (MPS) will be used for training")
    else:
        device = torch.device('cpu')
        print(f"  ⚠️  CPU will be used (training will be slow)")

        # Helpful hints
        if platform.system() == 'Darwin':
            print(f"\n💡 Hint: MPS requires macOS 12.3+ and PyTorch 2.0+")
            print(f"   Current: macOS {platform.mac_ver()[0]}, PyTorch {torch.__version__}")
        elif platform.system() in ['Linux', 'Windows']:
            print(f"\n💡 Hint: Install CUDA-enabled PyTorch for GPU acceleration")
            print(f"   Visit: https://pytorch.org/get-started/locally/")

    print(f"\n  Device object: {device}")

    # Test tensor creation
    print("\n🧪 Quick Test:")
    try:
        x = torch.randn(10, 10).to(device)
        y = x @ x.T
        print(f"  ✓ Successfully created and computed tensors on {device}")
        print(f"  ✓ Training should work on this device!")
    except Exception as e:
        print(f"  ✗ Error creating tensors on {device}: {e}")
        print(f"  ✗ There may be issues with GPU acceleration")

    print("\n" + "=" * 80)


if __name__ == '__main__':
    main()
