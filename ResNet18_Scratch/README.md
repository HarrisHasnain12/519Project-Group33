# ResNet-18 CNN (trained from scratch) for image classification on the fashion product images dataset

## AI Use and External Resources Acknowledgement

See AI_Use_Statement_ResNet18_Scratch.md (in this folder) for a complete list of AI code assistance and external resources used for implementing the ResNet-18 CNN from scratch model.

## External Dataset Acknowledgment

This folder contains the implementation of a ResNet-18 CNN model trained from scratch, to perform image classification on the "Fashion Product Images Dataset" from Kaggle, predicting the articleType label of an image as the target.

The "Fashion Product Images Dataset" is an openly available external dataset from kaggle.com, created and owned by Param Aggarwal. Here is the link: https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset

The dataset can be downloaded from the link above, but 01_data_download_and_preprocessing.ipynb already handles the download and stores the dataset in the correct location.

## Overview

I structured the files in this folder similar to the previous assignments in this course. To run the complete training / evaluation for the ResNet-18 CNN, just follow the below steps.

## Step 1 - Environment Setup

1. Make sure you are in an enviroment with a minimum Python version of 3.12 (check "python --version" in your terminal).

NOTE: This project should work with any python version 3.12 or higher (according to the minimum python versions of the required libaries), but I only tested in an environment on python 3.13.18 (latest 3.13 release). If the notebooks fail to run for some reason on a python version 3.12 or higher, I would recommend switching to an environment that uses python 3.13, and re-running them.

2. Navigate to this "ResNet18_Scratch" folder (containing this README.md file)

3. Install 00_requirements.txt in your enviroment by running "python -m pip install -r 00_requirements.txt" (or whatever command you need to use to install 00_requirements.txt).

4. When selecting the kernel for running the notebooks, use your environment from the previous steps

## Step 2 - Run the Notebooks

1. Run all cells (in order) in 01_data_download_and_preprocessing.ipynb. The fashion product images dataset will be downloaded from kaggle and preprocssed. The dataset could not be included in this folder's files in the repository because it is too large (~23GB), so it will be downloaded and stored in the "fashion_dataset" folder (in ResNet18_Scratch) when running the notebook for the first time.

Time: This takes around 15 minutes depending on internet speed. Once the dataset is downloaded, re-running the notebook will not re-download it.

2. Run all cells (in order) in 02_model_training_and_evaluation.ipynb. This notebook handels training and evaluating the ResNet-18 models (skips and no-skips). For each model, the notebook outputs the training and validation loss curve, macro f1-score on the test set, and confusion matrix. The trained model checkpoints are already saved to the model_checkpoints folder (in ResNet18_Scratch), so this notebook will use those checkpoints, instead of training again. If you want the model to train from scratch, just delete the model_checkpoints folder and re-run 02_model_training_and_evaluation.ipynb. The training and evaluation should produce similar results though, since the same seed is used every time.

Time: Training both models took around 20 minutes total on my Macbook pro's GPU (using MPS). CPU will likely be slower, and CUDA will likely be faster.
