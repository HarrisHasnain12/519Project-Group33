# Fine-tuning MobileNetV3-Large on fashion product images

These notebooks fine-tune an ImageNet-pretrained MobileNetV3-Large to predict a product photo’s `articleType`. They use Param Aggarwal’s [Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) and [TorchVision’s MobileNetV3-Large weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_large.html).

## 1. Set up the environment

1. Open a terminal in `Pretrained_MobileNet`, the folder containing `00_requirements.txt`.
2. Create a Python 3.13 virtual environment and activate it in that terminal.
3. Run these commands to install the dependencies and launch JupyterLab.

   ```sh
   python -m pip install -r 00_requirements.txt
   python -m jupyterlab
   ```

Use the same environment as the kernel for all four notebooks.

## 2. Download and verify the dataset

Open `01_download_dataset.ipynb`. For a fresh download, run both code cells in order. The first downloads and extracts the Kaggle archive into `fashion_dataset/`. Allow space for both the roughly 23 GiB archive and its extracted contents during this step.

If you already have the dataset, place `styles.csv` and the `images/` folder together in `fashion_dataset/fashion-dataset/` and run only the second code cell. For the dataset used in this project, it reports **44,441 JPEGs**.

## 3. Generate the train, validation, and test splits

Run all cells in `02_data_preprocessing.ipynb`. The notebook filters article types, assigns labels, and creates a stratified 70/15/15 split with seed 42. It writes `split_manifest.csv` and `class_counts.csv` under `fashion_dataset/`. Check for **24,303 training**, **5,208 validation**, and **5,208 test** images across **23 classes**. The final cell previews a normalized RGB tensor with shape `(3, 128, 96)`.

To reproduce the reported test results using the supplied checkpoint, continue directly to section 6. Run notebook 03 if you want to train a new model.

## 4. Fine-tune the model

In `03_train_mobilenet.ipynb`, run **Setup**, then **Full training**. The first model load downloads the pretrained weights.

1. **Setup** prints the device, split sizes, and class count. On an Apple GPU the device should read `mps`.
2. **GPU smoke test (optional)** runs one training step on a separate model to check your device and classifier. With the default settings, look for `Smoke test passed` and a logits shape of `(64, 23)`.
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

The reported run is saved in [results/mobilenet_v3_large/](results/mobilenet_v3_large/). Epoch 14 had the highest validation macro-F1 (0.9034). The run took 2 h 9 min 46 s including validation, with 3,439,007 trainable parameters out of 4,231,495 total.

## 6. Evaluate the saved checkpoint on the test set

After preparing the dataset and split in sections 2 and 3, open [04_test_evaluation.ipynb](04_test_evaluation.ipynb) and run its three code cells in order.

1. The first cell loads `results/mobilenet_v3_large/best.pt` and checks the split manifest hash and class labels against the checkpoint. For the supplied model, expect **epoch 14**, **5,208 test images**, and **23 classes**.
2. The second cell applies the saved image size and normalization settings, runs inference, and prints the held-out test metrics.
3. The third cell saves the metrics and figures under [results/mobilenet_v3_large/test/](results/mobilenet_v3_large/test/) and prints the five most frequent misclassifications by image count.

To evaluate a new run from notebook 03, change the `results` path in the first cell of notebook 04 to that run’s timestamped directory containing `best.pt`. Its test outputs will be written to a `test/` folder inside that directory.

| Test metric | Reported value |
| --- | ---: |
| Accuracy | 0.9182 |
| Macro precision | 0.9061 |
| Macro recall | 0.9034 |
| Macro F1 | 0.9040 |
| Cross-entropy loss | 0.4788 |

Use [metrics.json](results/mobilenet_v3_large/test/metrics.json) for the full-precision results and [per_class.csv](results/mobilenet_v3_large/test/per_class.csv) for precision, recall, F1, and support by article type. The [confusion matrix figure](results/mobilenet_v3_large/test/confusion_matrix.png) shows the fraction of each actual class assigned to each predicted class. The [counts CSV](results/mobilenet_v3_large/test/confusion_matrix_counts.csv) gives the corresponding image counts, with actual classes in rows and predictions in columns.
