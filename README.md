# PUSL3123 AI and Machine Learning - Assessment 1 Source Code (Group 137)

PyTorch code for the four set exercises on CIFAR-10 image classification. The four notebooks are submitted
**executed**: every output, table and figure is saved inside them, and the same values are in `results/` and
`figures/`.

| Notebook | Exercise | Runs trained | Measured time (Colab T4 GPU) |
|---|---|---|---|
| `Exercise_1_MLP_Classifier.ipynb` | 1 - Multi-Layer Perceptron | `mlp` | ~5 min (+ one-off CIFAR-10 download) |
| `Exercise_2_CNN_Classifier.ipynb` | 2 - Convolutional Neural Network | `cnn_baseline` (`mlp` re-used) | ~5 min |
| `Exercise_3_Regularisation.ipynb` | 3 - Dropout and data augmentation | `cnn_dropout`, `cnn_augmentation`, `cnn_dropout_aug` (baseline re-used) | ~30 min |
| `Exercise_4_Width_and_Depth.ipynb` | 4 - Network width and depth | `cnn_width_narrow`, `cnn_width_wide`, `cnn_depth_3`, `cnn_depth_4` (baseline re-used) | ~23 min |

Each notebook is self-contained: it downloads CIFAR-10, prepares the data, defines the models, trains, evaluates and
produces every table and figure used in the report.

## Use of generative AI

The code in these notebooks was written with the help of Claude (Anthropic), a generative AI tool, and was
executed and checked by the group. The full declaration is in Appendix A of the report.

## Folder contents

* `Exercise_*.ipynb` - the four executed notebooks.
* `results/<run>.json` - settings, learning curves (loss and accuracy per epoch), final training, validation and test
  metrics, parameter count, MACs, timing, confusion matrix and per-class accuracy for each run.
* `results/*.csv` - the summary tables shown in the notebooks (the values quoted in the report).
* `figures/*.png` - every figure produced by the notebooks (200 dpi).
* `requirements.txt` - Python packages.

Trained weights (`results/*.pt`) are not included to keep the ZIP small; the notebooks recreate them.

## Requirements

* Python 3.9 or later and the packages in `requirements.txt` (PyTorch 2.x, torchvision, NumPy, pandas, Matplotlib, Jupyter)
* An NVIDIA GPU is strongly recommended. The code also runs on a CPU, but training is much slower.
* Internet access on the first run, to download CIFAR-10 (about 170 MB) into `data/`.

The submitted results were produced with Python 3 on Google Colab, PyTorch 2.14.1, torchvision 0.29.1 and an
NVIDIA Tesla T4 GPU.

## How to reproduce the results

### Option A - Google Colab (recommended)
1. Open a notebook in Colab (*File > Upload notebook*).
2. Select *Runtime > Change runtime type > T4 GPU*.
3. Choose *Runtime > Run all* and allow Google Drive access when asked. Inside Colab, Section 0 saves the dataset,
   results and figures to `MyDrive/COMP2000_A1`, so the four notebooks share one `results/` folder (set
   `USE_GOOGLE_DRIVE = False` to keep files in the Colab session instead).
4. Run the notebooks in order (1 to 4). If Colab disconnects, reconnect and choose *Run all* again: finished runs are
   loaded from `results/` instead of being trained again.

### Option B - Local Jupyter
```bash
pip install -r requirements.txt
jupyter notebook
```
Run the notebooks in order (1 to 4). They share the `results/` folder, so finished runs are re-used.

`REUSE_RESULTS = True` (Section 1) loads a finished run from `results/` instead of training it again. To retrain
everything from scratch, set it to `False` or delete the `results/` folder. Note that the JSON files in this ZIP have
no matching `.pt` weights, so they are only re-used once a notebook has trained and saved the weights again.

## Shared experimental settings

| Setting | Value |
|---|---|
| Data split | 45,000 training / 5,000 validation (seed 42) from the official training set; official 10,000-image test set used only for final evaluation |
| Normalisation | per-channel mean and standard deviation of the 45,000 training images |
| Loss / optimiser | cross-entropy / Adam, learning rate 0.001 |
| Batch size / epochs | 128 / 30 |
| Model reported | final model after epoch 30 (same training budget for all runs) |
| Random seed | 42 for the data split, weight initialisation, batch order and augmentation |

## Notes on reproducibility

All random generators are seeded and cuDNN is set to deterministic mode. Some GPU operations are still not
bit-for-bit deterministic, so re-running on different hardware or library versions can change the accuracies
slightly (usually by a few tenths of a percentage point). The report quotes the values saved in `results/`.
