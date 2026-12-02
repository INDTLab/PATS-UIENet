# A Semi-supervised Physics-Aware Triple-Stream Underwater Image Enhancement Network (PATS-UIENet)

This repository contains the official implementation of the following paper:
> **A Semi-supervised Physics-Aware Triple-Stream Underwater Image Enhancement Network**<br>
> Shixuan Xu; Hao Qi; Wei Wang; Chao Huang; Jie Wen; Junyu Dong; Xinghui Dong<sup>*</sup><br>
> Pattern Recognition, 2026<br>

# Usage

### Train:

Use this line to train the model

```
    python3 train.py --cuda_id 0 --exp ./experiment/xxx.yml
```

### Test:

Use this line to predict results

```
    python3 predict.py --cuda_id 0 --exp ./experiment/xxx.yml
```
