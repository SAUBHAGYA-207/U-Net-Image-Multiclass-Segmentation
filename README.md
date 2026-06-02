# U-Net from Scratch for Multiclass Semantic Segmentation

## Project Overview

Implemented and trained a U-Net architecture from scratch in PyTorch for multiclass semantic segmentation on the Oxford-IIIT Pet Dataset. The objective of this project was to gain a first-principles understanding of encoder-decoder architectures, skip connections, segmentation losses, training pipelines, and evaluation methodologies used in modern computer vision systems.

Unlike framework-based implementations, the complete architecture, training pipeline, custom loss functions, evaluation metrics, and inference workflow were developed and debugged manually.

---

## Key Contributions

### Architecture Development

* Implemented U-Net from scratch using PyTorch.
* Developed custom:

  * Convolution Blocks
  * Encoder Blocks
  * Decoder Blocks
  * Bottleneck Module
* Implemented skip connections for preserving spatial information during upsampling.
* Designed the network for multiclass semantic segmentation.

### Data Pipeline

* Integrated Oxford-IIIT Pet Dataset.
* Built preprocessing pipelines for images and segmentation masks.
* Applied nearest-neighbor interpolation for categorical mask preservation.
* Implemented train, validation, and test dataloaders.

### Loss Engineering

* Implemented Cross Entropy Loss for multiclass classification.
* Developed a custom multiclass Dice Loss implementation.
* Combined Cross Entropy and Dice Loss for improved segmentation quality and training stability.

### Training & Evaluation

* Trained the model using GPU acceleration on Google Colab.
* Implemented model checkpointing and weight loading.
* Developed evaluation metrics:

  * Pixel Accuracy
  * Dice Score
  * Mean Intersection over Union (mIoU)
* Visualized predictions and compared segmentation quality across training stages.

---

## Challenges Solved

* Debugged tensor shape mismatches in encoder-decoder pathways.
* Resolved segmentation mask preprocessing errors caused by improper normalization.
* Diagnosed and fixed all-black prediction outputs.
* Implemented multiclass segmentation support.
* Designed and validated a custom Dice Loss implementation.
* Investigated training dynamics through metric-based checkpoint comparison.

---

## Training Progress & Model Selection

Multiple checkpoints were evaluated to study model convergence and determine the optimal stopping point.

### Validation Set Performance

| Epochs | Pixel Accuracy | Dice Score |       mIoU |
| ------ | -------------: | ---------: | ---------: |
| 10     |         84.01% |     75.75% |     63.27% |
| 30     |     **86.17%** | **79.11%** | **67.43%** |
| 50     |         85.85% |     78.10% |     66.28% |

### Observations

* Significant improvements were observed between 10 and 30 epochs.
* Mean IoU improved by more than 4 percentage points.
* Validation performance peaked at 30 epochs.
* Additional training beyond 30 epochs resulted in slight performance degradation, demonstrating the importance of checkpoint-based model selection.

The 30-epoch checkpoint was selected as the final model.

---

## Official Test Set Results

The best-performing checkpoint was evaluated on the official Oxford-IIIT Pet test split.

| Metric          |      Score |
| --------------- | ---------: |
| Pixel Accuracy  | **86.64%** |
| Dice Score      | **79.84%** |
| Mean IoU (mIoU) | **68.36%** |

### Result Summary

The model achieved strong generalization performance, with test metrics slightly exceeding validation metrics, indicating minimal overfitting and robust feature learning.

---

## Technologies Used

* Python
* PyTorch
* Torchvision
* NumPy
* Matplotlib
* Google Colab

---

## Skills Demonstrated

* Deep Learning
* Computer Vision
* Semantic Segmentation
* U-Net Architecture
* Encoder-Decoder Networks
* Skip Connections
* Loss Function Engineering
* Model Training & Validation
* Evaluation Metrics (Dice, IoU, Pixel Accuracy)
* PyTorch Development
* Debugging and Model Optimization

---

## Future Work

This project serves as the foundation for implementing Denoising Diffusion Probabilistic Models (DDPMs), where U-Net architectures act as the core denoising network. Future work includes implementing:

* Forward Diffusion Process
* Noise Scheduling
* Reverse Diffusion Sampling
* Noise Prediction Objectives
* DDPM Training Pipeline
* Image Generation from Scratch

The goal is to extend the understanding gained from segmentation-based U-Nets toward modern generative AI systems.
