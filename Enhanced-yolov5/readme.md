# Enhanced YOLOv5 for Aircraft Damage Detection

This repository contains the modified YOLOv5 implementation for the paper: "An Intelligent Inspection Method for Aircraft Damage Defect Based on Small Sample Data Augmentation" (ASCE's Journal of Aerospace Engineering, 2024).

This code is based on the original YOLOv5 repository and is specifically modified to reproduce the "Enhanced YOLOv5" model described in the paper.

##  Key Modifications

As described in the paper, the standard YOLOv5x architecture was enhanced to improve small object detection. This was achieved by:

1. Adding a P2 Detection Head: The standard YOLOv5 (P3, P4, P5) detection heads were augmented with a higher-resolution P2 head (stride 4) to create a 4-head detector (P2, P3, P4, P5).

2. Model Configuration: This new architecture is defined in the ```models/yolov5x_enhanced.yaml``` file. It uses the ```yolov5x``` depth and width multiples (1.33, 1.25) combined with the 4-head PANet structure.

3. Branding: Console log messages have been updated from "YOLOv5" to "Enhanced_YOLOv5" for clarity.


## Installation

1. Clone this repository:

    ```
    git clone https://https://github.com/THU-lcw/Plane_Damage_Inspection.git
    cd Enhanced-yolov5
    ```

2. Install requirements:

    ```
    pip install -r requirements.txt
    ```

## Reproducing the Paper

1. Dataset

This repository is data-agnostic. To train the model, you must provide your own dataset formatted in the YOLOv5 TXT format.

Create a ```data/my_dataset.yaml``` file that points to your data:

```
# Example data/my_dataset.yaml
path: ../datasets/my_dataset  # dataset root dir
train: images/train  # train images (relative to path)
val: images/val  # val images (relative to path)

# Classes
nc: 6  # number of classes
names: ['classA', 'classB', 'classC', 'classD', 'classE', 'classF']  # class names

```

2. Training

To train the "Enhanced_YOLOv5" model, run the following command. You must specify your data config file and the enhanced model config file.

```
python train.py --img 640 --batch 8 --epochs 300 \
--data data/my_dataset.yaml \
--cfg models/yolov5x_enhanced.yaml \
--weights '' \
--name Enhanced_YOLOv5_run

```

3. Detection (Inference)

To run inference using your newly trained model:

```
python detect.py --weights runs/train/Enhanced_YOLOv5_run/weights/best.pt --conf 0.25 --source /path/to/your/images/
```