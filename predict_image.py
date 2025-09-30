"""
YOLO-NAS prediction on test.jpg
Outputs visualization to output.jpg
"""

import torch
from super_gradients.training import models
from PIL import Image
import numpy as np

def predict_image():
    print("Loading YOLO-NAS model...")
    # Load pretrained YOLO-NAS model
    model = models.get("yolo_nas_s", pretrained_weights="coco")
    model.eval()
    
    print("Loading test.jpg...")
    # Load the image
    image_path = "test.jpg"
    
    print("Running prediction...")
    # Run prediction - the model handles image loading and preprocessing
    predictions = model.predict(image_path, conf=0.25)
    
    print("Saving output to output.jpg...")
    # Save the visualization
    predictions.save("output.jpg")
    
    print("✓ Prediction complete! Output saved to output.jpg")
    
    # Print detection results
    if hasattr(predictions, '_images_prediction_lst') and len(predictions._images_prediction_lst) > 0:
        pred = predictions._images_prediction_lst[0]
        if hasattr(pred, 'prediction'):
            num_detections = len(pred.prediction.bboxes_xyxy) if hasattr(pred.prediction, 'bboxes_xyxy') else 0
            print(f"\nDetected {num_detections} objects")

if __name__ == "__main__":
    predict_image()
