# DEOGFormer

**D**ual-branch **E**dge-**O**ptimized **G**lobal **Former** for real-time panoramic tunnel semantic segmentation.

## Abstract

This repository implements DEOGFormer, a dual-branch edge-optimized global network for real-time panoramic tunnel semantic segmentation. The main contributions are:

| Module | Full Name | Role |
|--------|-----------|------|
| **EFGB** | Edge Feature Guided Branch | Complements the main Transformer branch with edge and local detail cues during encoding |
| **CCFASFM** | Cross-Channel Feature Adaptive Screening Fusion Module | Adaptively fuses dual-branch features and highlights important regions |
| **MLAF** | Multi-Level Attention Fusion Decoder | Dynamically fuses four-scale features via channel and spatial attention in decoding |

## Project Structure

```
DEOGFormer/
├── nets/
│   ├── deogformer.py          # DEOGFormer, EFGB, CCFASFM, MLAF
│   ├── deogformer_training.py # Loss and training utilities
│   └── backbone.py            # MiT backbone (SegFormer)
├── deogformer.py              # Inference wrapper
├── train.py                   # Training script
├── predict.py                 # Prediction / demo
├── get_miou.py                # mIoU evaluation
└── requirements.txt
```

## Environment

```bash
pip install -r requirements.txt
```

Recommended: Python 3.8+, PyTorch 1.10+, CUDA (optional).

## Dataset (VOC format)

1. Place images under `VOCdevkit/VOC2007/JPEGImages/`
2. Place labels under `VOCdevkit/VOC2007/SegmentationClass/`
3. Run `python voc_annotation.py` to generate train/val lists
4. Set `num_classes` in `train.py` to **number of classes + 1**

## Training

```bash
python train.py
```

Key parameters in `train.py`: `num_classes`, `phi` (backbone: b0–b5), `input_shape`, `model_path` (optional pretrained backbone).

Trained weights are saved under `logs/`.

## Prediction

Edit `model_path`, `num_classes`, and `phi` in `deogformer.py`, then:

```bash
python predict.py
```

## Evaluation

```bash
python get_miou.py
```

## Pretrained Backbone

MiT backbone weights can be downloaded automatically (from the SegFormer-PyTorch release) when `pretrained=True` in `train.py`. Place custom full-model weights under `model_data/` or `logs/`.

> **Note:** Checkpoints trained with the old module names (`SegFormer`, `BFM`, `M1`, etc.) are not directly compatible after renaming. Retrain or remap state dict keys if you load legacy weights.

## Citation

If you use this code, please cite our work (paper link to be added) and acknowledge:

- [SegFormer](https://github.com/NVlabs/SegFormer) (NVIDIA)
- [segformer-pytorch](https://github.com/bubbliiiing/segformer-pytorch) (training pipeline)

## License

Code builds on NVIDIA SegFormer and the bubbliiiing PyTorch training framework. See upstream licenses for backbone and training utilities. Research use only unless otherwise specified.
