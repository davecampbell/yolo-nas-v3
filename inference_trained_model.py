"""
YOLO-NAS Inference Script
Run predictions using your trained custom model
"""

import os
import argparse
import torch
import numpy as np

# Fix for PyTorch 2.8.0 compatibility with super-gradients
torch.serialization.add_safe_globals([
    np.core.multiarray._reconstruct,
    np.ndarray,
    np.dtype,
    np.core.multiarray.scalar
])

from super_gradients.training import models

# Model configuration
CHECKPOINT_DIR = 'checkpoints/yolo_nas_box_detection'
CLASSES = ['box_low', 'box_med', 'box_high']
NUM_CLASSES = len(CLASSES)

def load_trained_model(checkpoint_path=None):
    """Load the trained YOLO-NAS model from checkpoint"""
    
    if checkpoint_path is None:
        # Try to find the best checkpoint
        checkpoint_path = os.path.join(CHECKPOINT_DIR, 'ckpt_best.pth')
        if not os.path.exists(checkpoint_path):
            # Try average model
            checkpoint_path = os.path.join(CHECKPOINT_DIR, 'average_model.pth')
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"No checkpoint found in {CHECKPOINT_DIR}. "
                "Please train the model first using train_yolo_nas.py"
            )
    
    print(f"Loading model from: {checkpoint_path}")
    
    # Load model architecture
    model = models.get(
        'yolo_nas_s',
        num_classes=NUM_CLASSES,
        checkpoint_path=checkpoint_path
    )
    
    model.eval()
    print("Model loaded successfully!")
    return model

def predict_image(model, image_path, output_path=None, conf_threshold=0.35):
    """
    Run prediction on a single image
    
    Args:
        model: Loaded YOLO-NAS model
        image_path: Path to input image
        output_path: Path to save output image (optional)
        conf_threshold: Confidence threshold for detections
    """
    
    print(f"\nProcessing: {image_path}")
    
    # Run prediction
    predictions = model.predict(image_path, conf=conf_threshold)
    
    # Save visualization if output path provided
    if output_path:
        predictions.save(output_path)
        print(f"Output saved to: {output_path}")
    else:
        # Generate default output name
        base_name = os.path.basename(image_path)
        name, ext = os.path.splitext(base_name)
        output_path = f"{name}_predicted{ext}"
        predictions.save(output_path)
        print(f"Output saved to: {output_path}")
    
    # Print detection summary
    if hasattr(predictions, '_images_prediction_lst') and len(predictions._images_prediction_lst) > 0:
        pred = predictions._images_prediction_lst[0]
        if hasattr(pred, 'prediction'):
            bboxes = pred.prediction.bboxes_xyxy
            labels = pred.prediction.labels
            confidences = pred.prediction.confidence
            
            print(f"\nDetections found: {len(bboxes)}")
            for i, (bbox, label, conf) in enumerate(zip(bboxes, labels, confidences)):
                class_name = CLASSES[int(label)]
                print(f"  {i+1}. {class_name}: {conf:.2f}")
    
    return predictions

def predict_folder(model, folder_path, output_folder=None, conf_threshold=0.35):
    """
    Run predictions on all images in a folder
    
    Args:
        model: Loaded YOLO-NAS model
        folder_path: Path to folder containing images
        output_folder: Path to save output images (optional)
        conf_threshold: Confidence threshold for detections
    """
    
    if output_folder is None:
        output_folder = f"{folder_path}_predictions"
    
    os.makedirs(output_folder, exist_ok=True)
    
    # Supported image extensions
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    
    # Get all image files
    image_files = [
        f for f in os.listdir(folder_path)
        if os.path.splitext(f.lower())[1] in image_extensions
    ]
    
    if not image_files:
        print(f"No images found in {folder_path}")
        return
    
    print(f"\nFound {len(image_files)} images to process")
    print(f"Output folder: {output_folder}")
    
    # Process each image
    for i, image_file in enumerate(image_files, 1):
        image_path = os.path.join(folder_path, image_file)
        output_path = os.path.join(output_folder, image_file)
        
        print(f"\n[{i}/{len(image_files)}] Processing {image_file}...")
        predict_image(model, image_path, output_path, conf_threshold)
    
    print(f"\n✓ All predictions completed! Results saved in: {output_folder}")

def main():
    parser = argparse.ArgumentParser(description='YOLO-NAS Inference on trained model')
    parser.add_argument('--image', type=str, help='Path to input image')
    parser.add_argument('--folder', type=str, help='Path to folder containing images')
    parser.add_argument('--output', type=str, help='Output path/folder')
    parser.add_argument('--checkpoint', type=str, help='Path to model checkpoint')
    parser.add_argument('--conf', type=float, default=0.35, help='Confidence threshold (default: 0.35)')
    
    args = parser.parse_args()
    
    # Load model
    print("=" * 60)
    print("YOLO-NAS Custom Model Inference")
    print("=" * 60)
    
    model = load_trained_model(args.checkpoint)
    
    print(f"\nModel classes: {CLASSES}")
    print(f"Confidence threshold: {args.conf}")
    
    # Run inference
    if args.image:
        predict_image(model, args.image, args.output, args.conf)
    elif args.folder:
        predict_folder(model, args.folder, args.output, args.conf)
    else:
        print("\nError: Please specify either --image or --folder")
        parser.print_help()
        return
    
    print("\n" + "=" * 60)
    print("Inference completed!")
    print("=" * 60)

if __name__ == "__main__":
    main()
