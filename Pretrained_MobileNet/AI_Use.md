# AI Use and External Resources — Pretrained MobileNetV3-Large

## AI Use Statement

I used AI tools in accordance with section “7.1. Use of AI tools” in the course outline. The planning, problem-solving, model design, and initial implementation were carried out by myself, drawing upon the knowledge and concepts covered throughout this course. AI assistance was primarily used to support repetitive implementation tasks, such as adding print statements, saving plots and results to specified locations, and improving documentation. AI tools were also used to review my implementation, suggest improvements, refactor code for readability, troubleshoot setup issues, and identify and fix errors. All AI-generated code and suggestions were reviewed and critically evaluated by myself before being incorporated into the implementation. All use of AI tools, their contributions, and the methods used to verify their outputs are documented in the table below.

## External Resources Use Statement

I referred to the techniques covered in assignments 2 and 4 of this course (ENSF 519.53 Fall 2026 – Applied Deep Learning) when planning my pretrained MobileNetV3-Large implementation. Assignment 2 provided a reference for dataset preparation, data loaders, and CNN training and evaluation. Assignment 4 provided a reference for using pretrained models, freezing model parameters, and adapting a model to a new classification task.

The model implementation used TorchVision’s MobileNetV3-Large architecture and `IMAGENET1K_V2` weights. The final classification layer was replaced with a 23-class output layer, and the last four feature blocks and classifier were fine-tuned on the Fashion Product Images Dataset from Kaggle to predict the `articleType` label of an image.

The following resources were used:

- **ENSF 519.53 – Assignment 2:** Object Detection on a Table.
- **ENSF 519.53 – Assignment 4:** Adapting CLIP to Traffic Signs.
- **Fashion Product Images Dataset – Param Aggarwal.** [Kaggle dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset)
- **TorchVision MobileNetV3-Large and pretrained `IMAGENET1K_V2` weights.** [Model and weights documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_large.html)
- **Python libraries** used for implementation and evaluation, including PyTorch, TorchVision, scikit-learn, KaggleHub, Pillow, NumPy, pandas, and Matplotlib. Package versions are recorded in `00_requirements.txt`.

## AI Use Table

| Source (tool) | Prompt summaries | Contribution  | How I verified it |
| --- | --- | --- | --- |
| OpenAI Codex (AI coding assistant), OpenAI, 2026. https://openai.com/codex/ | Prompt summary — Briefly expand the instructions I drafted above the cells in all four notebooks. | Codex expanded and polished the instructions I wrote. | I proofread the revised instructions to check that they conveyed what I intended. |
| OpenAI Codex (AI coding assistant), OpenAI, 2026. https://openai.com/codex/ | Prompt summary — Briefly summarize the ResNet-18 preprocessing implementation so I know what to look for when comparing it with mine. | Codex summarized the preprocessing steps in the ResNet-18 implementation. | I used the summary to identify what to look for, then checked it against the ResNet-18 code as I read through it. |
| OpenAI Codex (AI coding assistant), OpenAI, 2026. https://openai.com/codex/ | Prompt summary — Verify that the training, validation, and test counts printed by the second code cell in `02_data_preprocessing.ipynb` match the expected split. | Codex checked that the reported totals of 24,303 training, 5,208 validation, and 5,208 test images matched the expected 70/15/15 split. | I randomly selected a few classes, calculated their expected split counts by hand, and compared them with the corresponding counts. |
| OpenAI Codex (AI coding assistant), OpenAI, 2026. https://openai.com/codex/ | Prompt summary — Why is my validation loss rising while macro-F1 improves, and which metric should I use to pick a checkpoint? | Codex explained why the metrics can diverge and recommended validation macro-F1 given the class imbalance. | I reviewed the loss curves and validation macro-F1 across all 15 epochs and confirmed that the selected checkpoint was from epoch 14, which had the highest macro-F1. |
| OpenAI Codex (AI coding assistant), OpenAI, 2026. https://openai.com/codex/ | Prompt summary — Review my README draft, address the inline instructions I left, and check the setup steps. | Codex reviewed the draft, addressed my inline notes, and checked the setup instructions. | I proofread the revised README. |
| OpenAI Codex (AI coding assistant), OpenAI, 2026. https://openai.com/codex/ | Prompt summary — Check `00_requirements.txt` and list any missing dependencies. | Codex compared the requirements file with the notebook imports and listed missing packages. | I found the corresponding imports in the notebooks and added the missing packages to `00_requirements.txt`. |
| OpenAI Codex (AI coding assistant), OpenAI, 2026. https://openai.com/codex/ | Prompt summary — Review my notebook code and list a few ways to refactor it for readability and possibly improved performance. | Codex listed possible refactors and readability improvements. | I reviewed the code, applied the suggestions that seemed useful, and checked the revised code. |
| OpenAI Codex (AI coding assistant), OpenAI, 2026. https://openai.com/codex/ | Prompt summary — Helped me troubleshoot setup and debugging issues in the MobileNet notebooks. | Codex helped diagnose issues and suggested setup and debugging steps. | I ran the notebooks and checked that they produced the expected output. |
