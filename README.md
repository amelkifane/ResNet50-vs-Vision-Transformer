# ResNet50 vs Vision Transformer (ViT): Cats and Dogs Classification

Pattern Recognition project comparing a convolutional network (ResNet50) with a Vision Transformer (ViT-Base/16) using transfer learning in PyTorch.

**Author:** Amel Kifane

## Overview

Both models are loaded with pretrained ImageNet weights through `timm`. Their layers are frozen and only a new 2-class head is trained.

## Dataset

[cats_and_dogs_filtered](https://download.mlcc.google.com/mledu-datasets/cats_and_dogs_filtered.zip), downloaded automatically by the notebook.

| Split | Images |
|---|---|
| Training | 2,000 |
| Validation | 1,000 (500 cats, 500 dogs) |

## Settings

| Parameter | Value |
|---|---|
| Image size | 224 × 224 |
| Batch size | 16 |
| Augmentation | Random horizontal flip (training only) |
| Loss / Optimizer | CrossEntropyLoss / AdamW (lr = 0.001) |
| Epochs | 5 (best validation weights restored) |
| Hardware | Google Colab, T4 GPU |

## Results

| Model | Accuracy | Precision | Recall | F1-score | Errors | Training time |
|---|---|---|---|---|---|---|
| ResNet50 | 98.6% | 0.9861 | 0.986 | 0.986 | 14 | 104 s |
| ViT | **99.7%** | **0.9970** | **0.997** | **0.997** | **3** | 233 s |

Precision, recall and F1-score are macro averages. ViT was more accurate; ResNet50 trained about 2.2 times faster.

## How to Run

1. Open `tpR1.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime > Change runtime type > T4 GPU**.
3. Run all cells.

To run locally, install the dependencies first:

```bash
pip install torch torchvision timm scikit-learn numpy pandas matplotlib seaborn jupyter
```

The notebook uses `/content/` paths and `wget`, so change the paths if you run it outside Colab.

## Limitations

- No separate test set: the validation set is used both to select the best epoch and to report the results.
- One run per model, without a fixed random seed.
- `model.train()` updates ResNet50's batch normalization statistics even though its weights are frozen.
- The default pretraining data of the two `timm` models is likely different (ImageNet-21k for ViT, ImageNet-1k for ResNet50).
- ImageNet mean and std are used for both models, although this ViT normally expects 0.5.

