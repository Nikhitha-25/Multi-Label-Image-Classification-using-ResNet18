## Multi-Label Image Classification using ResNet18
## Problem Statement
This project implements a Multi-Label Image Classification model using a pretrained ResNet18 architecture.

Each image may contain multiple attributes simultaneously.
There are 4 binary attributes, and each image can have:
1 → Attribute present
0 → Attribute absent
NA → Attribute information unavailable

The goal is to train a deep learning model that predicts all applicable attributes for a given image.

## Dataset Structure
Multilabel/
│
├── images/
│     ├── image_0.jpg
│     ├── image_1.jpg
│     └── ...
│
├── labels.txt


## Label Format Example
image_0.jpg 1 NA 0 1
image_1.jpg NA 0 0 0

## Each row contains:
image_name attr1 attr2 attr3 attr4
Model Details
Backbone: ResNet18 (ImageNet pretrained)
Final layer modified to 4 outputs
Loss Function: BCEWithLogitsLoss
Optimizer: Adam
Input size: 224×224

## Handling NA Values
Images with NA labels were not removed.
A mask tensor was used to ignore loss computation for unknown labels during training.

## Class Imbalance
The dataset is imbalanced.
Possible handling methods include:
pos_weight in BCEWithLogitsLoss
Weighted sampling
Focal loss

## Output
Training loss curve plotted
Model saved as multilabel_model.pth
Inference script predicts attributes for a new image using sigmoid + threshold (0.5)

## Conclusion
The project successfully implements:
Custom dataset handling
Mask-based loss computation
Fine-tuning of pretrained ResNet
Multi-label prediction pipeline
