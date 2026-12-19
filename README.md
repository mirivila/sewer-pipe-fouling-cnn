# Sewer pipe fouling classification with CNNs

My Master's thesis at Universitat Politècnica de Catalunya (MSc in Industrial Engineering and Management, 2024). It received a cum laude grade and the Col·legi d'Enginyers de Catalunya award for best youth innovation project.

**Question:** can a CNN tell how dirty a sewer pipe is from an inspection-camera image, so that maintenance crews go where they are actually needed?

## Data

- 2,592 inspection images (640×360 RGB) from the Catalan sewer network, provided by CETAQUA (Centre Tecnològic de l'Aigua).
- Four balanced classes, 648 images each: `clean`, `dirty`, `very dirty`, `obstructed`.
- Hold-out split: 90% train, 5% validation, 5% test (30 images per class in test).

**The data is proprietary and is not included in this repository.** The notebooks expect it under `data/` (see `notebooks/01_data_preparation.ipynb` for the expected layout and label CSVs).

## Approach

1. **Baselines:** AlexNet, GoogLeNet, ResNet18 and SqueezeNet trained from scratch.
2. **Custom networks:** lightweight residual CNNs written from scratch in PyTorch (`ResNet1Block`, `ResNet2Blocks`), with hidden sizes and learning rate tuned with Ray Tune (ASHA scheduler).
3. **Transfer learning:** ImageNet-pretrained GoogLeNet and ResNet18, either fine-tuned end to end or used as frozen feature extractors with a new classifier head.
4. **Model selection** on macro F1, because no class's errors are more costly than another's.

## Results (test set, macro average)

| Model | F1 | Precision | Recall |
|---|---|---|---|
| GoogLeNet, from scratch | 0.30 | 0.33 | 0.38 |
| ResNet18, from scratch | 0.39 | 0.43 | 0.45 |
| Custom CNN, 1 residual block | 0.31 | 0.48 | 0.35 |
| Custom CNN, 2 residual blocks | 0.34 | 0.54 | 0.38 |
| GoogLeNet, transfer learning (feature extractor) | 0.18 | 0.22 | 0.28 |
| **ResNet18, transfer learning (feature extractor)** | **0.51** | **0.53** | **0.52** |

Random guessing would score 0.25 on four balanced classes.

## What I learned

- **Frozen pretrained features beat everything else.** With about 2.6k images, keeping ImageNet weights and training only the head worked better than fine-tuning or training from scratch.
- **Small custom networks matched the big architectures trained from scratch,** at a fraction of the compute.
- **Extreme classes are easy; the middle is hard.** Clean and obstructed pipes are recognised far more reliably than dirty vs very dirty.
- **Validation loss and F1 were not correlated** with a 5% validation set. The test set is too small for confident conclusions, so the main constraint is data, not architecture.

## Repository

```
notebooks/
  01_data_preparation.ipynb   # frame extraction from inspection videos, label CSVs, splits
  02_models_training.ipynb    # dataset, models, training loop, metrics, Ray Tune, evaluation
```

Originally run on Google Colab (free GPU tier). To run locally: `pip install -r requirements.txt`, put the data under `data/`, and open the notebooks.

The full thesis (in Catalan) is available from UPC.
