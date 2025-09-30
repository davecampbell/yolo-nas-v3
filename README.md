# YOLO-NAS Custom Training Setup

This project is set up to train YOLO-NAS models on a custom box detection dataset with 3 classes: `box_low`, `box_med`, and `box_high`.

## Environment Setup ✓

The Python 3.10 virtual environment is already configured with all dependencies installed.

To activate the environment:
```bash
source venv/bin/activate
```

## Dataset Structure

Your dataset is organized in YOLO format at `data/data_clean_yolo/`:
```
data/data_clean_yolo/
├── classes.txt          # Class names
├── train/
│   ├── images/         # Training images
│   └── labels/         # Training labels (YOLO format)
└── val/
    ├── images/         # Validation images
    └── labels/         # Validation labels (YOLO format)
```

**Classes:**
- 0: box_low
- 1: box_med
- 2: box_high

## Training the Model

### Quick Start

To start training with default settings (100 epochs):
```bash
source venv/bin/activate
python train_yolo_nas.py
```

### Training Configuration

The training script (`train_yolo_nas.py`) includes:
- **Model**: YOLO-NAS-S (small) with COCO pretrained weights
- **Epochs**: 100 (configurable)
- **Batch Size**: 8 (configurable based on memory)
- **Input Size**: 640x640
- **Optimizer**: AdamW with learning rate 5e-4
- **Loss**: PPYoloE Loss
- **Metrics**: mAP@0.50

### Customizing Training Parameters

Edit the following variables in `train_yolo_nas.py`:

```python
EPOCHS = 100          # Number of training epochs
BATCH_SIZE = 8        # Batch size (reduce if out of memory)
INPUT_SIZE = 640      # Input image size
```

For different model sizes:
- `yolo_nas_s` - Small (fastest, less accurate)
- `yolo_nas_m` - Medium (balanced)
- `yolo_nas_l` - Large (slowest, most accurate)

### Training Output

Training checkpoints will be saved to:
```
checkpoints/yolo_nas_box_detection/
├── ckpt_best.pth        # Best model based on validation mAP
├── average_model.pth    # EMA averaged model
├── ckpt_latest.pth      # Latest checkpoint
└── logs/                # Training logs
```

## Running Inference

### Using the Trained Model (Visual Results)

After training, use `inference_trained_model.py` to run predictions with visual output:

**Single Image:**
```bash
python inference_trained_model.py --image path/to/image.jpg --output result.jpg
```

**Folder of Images:**
```bash
python inference_trained_model.py --folder path/to/images/ --output predictions/
```

**Adjust Confidence Threshold:**
```bash
python inference_trained_model.py --image test.jpg --conf 0.5
```

**Custom Checkpoint:**
```bash
python inference_trained_model.py --image test.jpg --checkpoint checkpoints/yolo_nas_box_detection/ckpt_best.pth
```

### Exporting Predictions as Data

Use `export_predictions.py` to save predictions in structured data formats (YOLO, JSON, CSV):

**Single Image Export:**
```bash
python export_predictions.py \
  --image path/to/image.jpg \
  --output predictions_data \
  --checkpoint checkpoints/yolo_nas_box_detection/RUN_20250930_000249_099175/ckpt_best.pth \
  --conf 0.25
```

**Batch Folder Export:**
```bash
python export_predictions.py \
  --folder path/to/images/ \
  --output predictions_data \
  --checkpoint checkpoints/yolo_nas_box_detection/RUN_20250930_000249_099175/ckpt_best.pth \
  --conf 0.25
```

**Choose Specific Formats:**
```bash
python export_predictions.py \
  --folder images/ \
  --output predictions \
  --formats json csv
```

**Export Formats:**
- **YOLO Format (.txt)**: Standard YOLO annotations - `class_id x_center y_center width height`
- **JSON Format (.json)**: Complete detection data including confidence, bounding boxes in multiple formats, and image metadata
- **CSV Format (.csv)**: Tabular format for easy analysis in Excel, pandas, or other data tools
- **Summary CSV**: When processing folders, creates `_summary_all_predictions.csv` consolidating all detections

**Example JSON Output:**
```json
{
  "image_path": "image.jpg",
  "image_width": 4080,
  "image_height": 3072,
  "num_detections": 3,
  "detections": [
    {
      "class_id": 2,
      "class_name": "box_high",
      "confidence": 0.74,
      "bbox": {
        "x1": 1486.6, "y1": 1681.4,
        "x2": 2387.4, "y2": 2357.6,
        "x_center_norm": 0.474, "y_center_norm": 0.657,
        "width_norm": 0.220, "height_norm": 0.220
      }
    }
  ]
}
```

### Using Pretrained COCO Model (Demo)

To test with the COCO pretrained model before training:
```bash
python predict_image.py
```

## Testing Scripts

### Smoke Test
Verifies YOLO-NAS installation and basic functionality:
```bash
python test_yolo_nas.py
```

### Prediction Demo
Tests pretrained COCO model on `test.jpg`:
```bash
python predict_image.py
```

## System Information

- **Python**: 3.10.18
- **PyTorch**: 2.8.0
- **Super Gradients**: 3.7.1
- **Device**: CPU (macOS) - GPU training would be faster if available
- **Dataset**: ~50 training images, validation split included

## Training Tips

1. **Start with fewer epochs** (e.g., 10-20) to test the pipeline before running full training
2. **Monitor validation metrics** - training will automatically save the best model
3. **Batch size** - If you get out of memory errors, reduce BATCH_SIZE in train_yolo_nas.py
4. **Learning rate** - The default 5e-4 works well for transfer learning from COCO weights
5. **Data augmentation** - Built into the dataloaders automatically
6. **CPU Training** - Will be slower than GPU but still functional for small datasets

## Workflow

1. ✓ **Environment Setup** - Virtual environment created and dependencies installed
2. ✓ **Dataset Prepared** - YOLO format labels in proper structure
3. **Train Model** - Run `python train_yolo_nas.py`
4. **Monitor Training** - Check console output and logs
5. **Inference** - Use `inference_trained_model.py` on new images

## File Descriptions

- `train_yolo_nas.py` - Main training script
- `inference_trained_model.py` - Run predictions with visual output (saves images with bounding boxes)
- `export_predictions.py` - Export predictions as structured data (YOLO/JSON/CSV formats)
- `test_yolo_nas.py` - Smoke test for YOLO-NAS installation
- `predict_image.py` - Demo script using pretrained COCO model
- `data/dataset.yaml` - Dataset configuration
- `requirements_exact.txt` - Python dependencies
- `debug_inference.py` - Debug script for troubleshooting model predictions

## Troubleshooting

**Out of Memory:**
- Reduce BATCH_SIZE in train_yolo_nas.py
- Use a smaller model (yolo_nas_s instead of yolo_nas_m)

**Slow Training:**
- Expected on CPU. Each epoch may take several minutes
- Consider using a GPU-enabled machine for faster training

**Model Not Loading:**
- Ensure training completed and checkpoint exists in `checkpoints/yolo_nas_box_detection/`
- Check the checkpoint path in inference script

## Next Steps

After training completes:
1. Check the validation mAP score - aim for >0.5 for good performance
2. Run inference on validation images to visually inspect results
3. Export predictions as data for analysis using `export_predictions.py`
4. If performance is poor, consider:
   - Training for more epochs
   - Collecting more training data
   - Using data augmentation
   - Trying a larger model (yolo_nas_m or yolo_nas_l)
   - Lowering confidence threshold (try `--conf 0.25` or `--conf 0.20`)

## Use Cases for Exported Data

- **Data Analysis**: Import CSV into pandas/Excel for statistical analysis of detections
- **Further Training**: Use YOLO format labels to create new training datasets or augment existing ones
- **API Integration**: Use JSON format for web services and application integration
- **Visualization**: Load coordinates from any format to draw custom bounding boxes
- **Quality Control**: Review predictions in spreadsheet format to identify patterns or issues
- **Batch Processing**: Process entire folders and get consolidated results in summary CSV

## Additional Resources

- [Super Gradients Documentation](https://github.com/Deci-AI/super-gradients)
- [YOLO-NAS Paper](https://deci.ai/blog/yolo-nas-object-detection-foundation-model/)
