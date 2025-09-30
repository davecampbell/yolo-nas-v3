"""
Debug script to check model predictions
"""

import torch
import numpy as np
from super_gradients.training import models
from PIL import Image

# Fix for PyTorch 2.8.0 compatibility
torch.serialization.add_safe_globals([
    np.core.multiarray._reconstruct,
    np.ndarray,
    np.dtype,
    np.core.multiarray.scalar
])

CLASSES = ['box_low', 'box_med', 'box_high']
NUM_CLASSES = len(CLASSES)

# Load model
checkpoint_path = 'checkpoints/yolo_nas_box_detection/RUN_20250930_000249_099175/ckpt_best.pth'
print(f"Loading model from: {checkpoint_path}")

model = models.get(
    'yolo_nas_s',
    num_classes=NUM_CLASSES,
    checkpoint_path=checkpoint_path
)

model.eval()
print("Model loaded!")

# Test image
image_path = 'data/data_clean_yolo/train/images/image_136_jpg.rf.6079a95376a83ed432d3a5664f2614a4.jpg'
print(f"\nTesting on: {image_path}")

# Get image size
img = Image.open(image_path)
print(f"Image size: {img.size}")

# Run prediction with very low confidence
predictions = model.predict(image_path, conf=0.01)

print(f"\nPrediction object type: {type(predictions)}")
print(f"Has _images_prediction_lst: {hasattr(predictions, '_images_prediction_lst')}")

if hasattr(predictions, '_images_prediction_lst'):
    print(f"Number of predictions: {len(predictions._images_prediction_lst)}")
    
    if len(predictions._images_prediction_lst) > 0:
        pred = predictions._images_prediction_lst[0]
        print(f"\nPrediction type: {type(pred)}")
        print(f"Has prediction attr: {hasattr(pred, 'prediction')}")
        
        if hasattr(pred, 'prediction'):
            p = pred.prediction
            print(f"\nPrediction object: {type(p)}")
            print(f"Attributes: {dir(p)}")
            
            if hasattr(p, 'bboxes_xyxy'):
                print(f"\nBboxes shape: {p.bboxes_xyxy.shape if hasattr(p.bboxes_xyxy, 'shape') else len(p.bboxes_xyxy)}")
                print(f"Bboxes: {p.bboxes_xyxy}")
            
            if hasattr(p, 'labels'):
                print(f"Labels: {p.labels}")
            
            if hasattr(p, 'confidence'):
                print(f"Confidences: {p.confidence}")
