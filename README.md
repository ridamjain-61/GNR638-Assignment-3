# Zero-DCE Architectures

This repository contains two folders implementing the Zero-DCE architecture:

1. `Zero-DCE-from-scratch/`: The original unedited structural implementation.
2. `My-DCE/`: A refactored and modularized structure with exactly the same underlying architecture.

## Running instructions for `Zero-DCE-from-scratch`

**1. Training**
Navigate to the `Zero-DCE-from-scratch` directory and run:

```bash
cd Zero-DCE-from-scratch
python lowlight_train.py
```
*(The paths have been adjusted to natively point to `../data/train_data/` so it will pick up the parent directory's datasets directly).*

**2. Testing**
To test the original model on the `test_data`, simply run:

```bash
python lowlight_test.py
```

## Running instructions for `My-DCE`

**1. Training**
Navigate to the `My-DCE` directory and run the modularized training script:

```bash
cd My-DCE
python train.py --num_epochs 100
```
*This will iteratively save `EpochX.pth` weight files in `My-DCE/snapshots/`.*

**2. Testing**
To test the newly trained models on `test_data`, you can specify your desired checkpoint:

```bash
python test.py --model_path snapshots/Epoch9.pth
```
The enhanced testing output images will be stored in `../data/result/My-DCE_tests/`.
