"""
Smoke test for YOLO-NAS model
This script verifies that super-gradients and YOLO-NAS are properly installed
"""

import torch
from super_gradients.training import models

def test_yolo_nas():
    print("=" * 60)
    print("YOLO-NAS Smoke Test")
    print("=" * 60)
    
    # Check PyTorch and CUDA availability
    print(f"\n1. PyTorch version: {torch.__version__}")
    print(f"2. CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   CUDA version: {torch.version.cuda}")
        print(f"   Device name: {torch.cuda.get_device_name(0)}")
    else:
        print("   Running on CPU")
    
    # Test YOLO-NAS model loading
    print("\n3. Testing YOLO-NAS model loading...")
    try:
        # Load a pretrained YOLO-NAS model (small version for quick test)
        model = models.get("yolo_nas_s", pretrained_weights="coco")
        print("   ✓ YOLO-NAS-S model loaded successfully!")
        print(f"   Model type: {type(model).__name__}")
        
        # Test inference with dummy input
        print("\n4. Testing model inference...")
        dummy_input = torch.randn(1, 3, 640, 640)
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
        print("   ✓ Model inference successful!")
        print(f"   Output type: {type(output)}")
        
        print("\n" + "=" * 60)
        print("✓ All tests passed! YOLO-NAS is ready for training.")
        print("=" * 60)
        
    except Exception as e:
        print(f"   ✗ Error: {str(e)}")
        print("\n" + "=" * 60)
        print("✗ Test failed. Please check the error above.")
        print("=" * 60)
        raise

if __name__ == "__main__":
    test_yolo_nas()
