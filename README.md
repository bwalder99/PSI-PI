# PSI-PI

PSI-PI provides an implementation for image restoration experiments on the Urban100 dataset.

## Requirements

- Python
- CUDA-enabled PyTorch
- PyTorch, torchvision, Lightning/Fabric, Pillow, NumPy, and Matplotlib


## Training

Start a single-GPU inpainting training run:

```powershell
python train_EAR.py --num_nodes 1 --devices 1 --epochs 2000 --batch_size 16 --mask_rate 0.3 --lr 1e-3
```

Training logs and checkpoints are written to `ckp/<timestamp>_joint/`. The resulting checkpoints are `f_ckp.pth.tar` and `R_ckp.pth.tar`.

Additional options include `--epochs`, `--batch_size`, `--mask_rate`, `--tau`, `--sigma`, `--gamma`, `--lr`, and `--weight_decay`.

## Evaluation

Place the trained checkpoints in `ckp/test_model/`:

```text
ckp/test_model/f_ckp.pth.tar
ckp/test_model/R_ckp.pth.tar
```

Run the evaluation script:

```powershell
python test_EAR.py
```

Evaluation metrics and reconstructed images are written to `evaluation/<timestamp>/`.