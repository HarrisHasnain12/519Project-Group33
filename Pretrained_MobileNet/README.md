# Fine-tuning MobileNetV3-Large on fashion product images

These notebooks fine-tune an ImageNet-pretrained MobileNetV3-Large to predict a product photo’s `articleType`. They use Param Aggarwal’s [Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) and [TorchVision’s MobileNetV3-Large weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_large.html).

## 1. Set up the environment

From the repository root, run the following commands in a macOS or Linux terminal with Python 3.13 installed. Create the environment once.

```bash
cd Pretrained_MobileNet
python3.13 -m venv ~/.venvs/ensf519-mobilenet
source ~/.venvs/ensf519-mobilenet/bin/activate
python -m pip install -r 00_requirements.txt
python -m jupyterlab
```

Use the Python kernel from that environment for all three notebooks. In VS Code, open `Pretrained_MobileNet/` and select the same interpreter in the notebook kernel picker. Training automatically selects Apple MPS, CUDA, or CPU according to availability.

## 2. Download and verify the dataset

Open `01_download_dataset.ipynb`. For a fresh download, run both code cells in order. The first downloads and extracts the Kaggle archive into `fashion_dataset/`. Allow space for both the roughly 23 GiB archive and its extracted contents during this step.

If you already have the dataset, place `styles.csv` and the `images/` folder together in `fashion_dataset/fashion-dataset/` and run only the second code cell. For the dataset used in this project, it reports **44,441 JPEGs**.

## 3. Generate the train, validation, and test splits

Run all cells in `02_data_preprocessing.ipynb`. The notebook filters article types, assigns labels, and creates a stratified 70/15/15 split with seed 42. It writes `split_manifest.csv` and `class_counts.csv` under `fashion_dataset/`. Check for **24,303 training**, **5,208 validation**, and **5,208 test** images across **23 classes**. The final cell previews a normalized RGB tensor with shape `(3, 128, 96)`.

## 4. Fine-tune the model

Open `03_train_mobilenet.ipynb` and run its three code cells in order.

1. **Setup** prints the device, split sizes, and class count. On an Apple GPU the device should read `mps`.
2. **GPU smoke test** downloads the pretrained weights on first use and runs one training step. With the default settings, look for `Smoke test passed` and a logits shape of `(64, 23)`.
3. **Full training** starts a fresh 15-epoch run from the pretrained weights. Each epoch prints training loss, validation loss, validation macro-F1, and elapsed seconds. Keep the dataset drive connected throughout the run.

## 5. Find the checkpoint and training results

The training cell prints its timestamped output directory under `fashion_dataset/training_runs/`. Each run has its own directory.

| File | Contents |
| --- | --- |
| `best.pt` | Model weights from the epoch with the highest validation macro-F1, plus the epoch, score, class names, and settings |
| `config.json` | Training settings, device, parameter counts, and split manifest hash |
| `history.csv` | Per-epoch training loss, validation loss, validation macro-F1, and timing |
| `summary.json` | Best epoch, best validation macro-F1, total training time, and parameter counts |
| `loss_curves.png` | Training and validation loss by epoch |

Use the checkpoint and metrics from the same run directory when comparing models. Notebook 03 reports validation performance. The test split in the manifest is reserved for final evaluation.
