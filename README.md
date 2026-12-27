# DHO-LoRA: breast ultrasound lesion segmentation on unseen scanners

This repository holds the code for the paper *DHO-LoRA* (under preparation). It covers training, calibration and evaluation.

**Question.** A segmentation model is trained on breast ultrasound images from a few hospitals. When it is used on a scanner it has never seen, is it still accurate? And can we trust how confident it says it is?

**Method.** A frozen DINOv2 ViT-B/14 encoder is adapted with LoRA (rank 8 on the query and value weights of all 12 blocks) and paired with a light decoder. Only 3.01 M of 89.6 M parameters are trained (3.4 %).

DHO-LoRA is an ensemble of three such models. Each member is trained with one source dataset held out. Its temperature is then fitted on that held-out dataset, so every member learns how confident it may be on a scanner it does not know. The ensemble's Soft Dice Confidence (SDC) is then used to accept a prediction or refer the scan to a radiologist.

## Workflow

![Workflow of the study](figures/fig1_workflow.png)

## Architecture

![Architecture of DHO-LoRA](figures/fig2_architecture.png)

## Datasets

All five datasets are public under CC BY 4.0. They are **not** included here; the notebook downloads them (Step 2).

| Role | Dataset | Images | Link |
|---|---|---|---|
| Training (source) | BUS-BRA | 1,875 | https://zenodo.org/records/8231412 |
| Training (source) | BUSI_WHU | 927 | https://data.mendeley.com/datasets/k6cpmwybk3/3 |
| Training (source) | BUS-UC | 811 | https://data.mendeley.com/datasets/3ksd7w7jkx/1 |
| Test only (unseen) | BUS-UCLM | 683 | https://data.mendeley.com/datasets/7fvgj4jsp7/3 |
| Test only (unseen) | BrEaST | 256 | https://www.cancerimagingarchive.net/collection/breast-lesions-usg/ |

## Main results

| | BUS-UCLM | BrEaST |
|---|---|---|
| Dice, U-Net | 78.6 % | 77.8 % |
| Dice, DINOv2 + LoRA | **80.3 %** | **83.0 %** |
| Over-confidence (SDC minus real Dice), seed ensemble | 7.2 points | 6.6 points |
| Over-confidence, DHO-LoRA | **2.3 points** | **2.5 points** |
| Dice of the 80 % most confident scans (DHO-LoRA) | 85.1 % | 87.7 % |

## Repository contents

| Folder | What is inside |
|---|---|
| `notebook/DHO-LoRA_full_code.ipynb` | All the code, in the order it runs, with the outputs of the real runs. It covers setup, datasets, image preparation, the split, the models, training, evaluation, repeated runs, leave-one-dataset-out runs, extra baselines, and the tables for the paper. |
| `scripts/` | Steps 9b to 9f as separate files (the same code as those notebook cells): leave-one-dataset-out evaluation, the full fine-tuning baseline, nnU-Net (not finished, no results used), the evaluation of the extra baselines, and the extra analyses. |
| `figures/` | The workflow and architecture figures of the paper. |
| `results/` | Result files: `results.json` (main results), `results_lodo.json` (leave-one-dataset-out results), `results_baselines.json` (full fine-tuning), `results_extra.json` (boundary accuracy, lesion-free images and near-duplicate check), the dataset summary, the training cost, the image perturbations used, and `training_logs.json` with the training log of 16 of the runs (epochs, loss, validation Dice). |

## How to run

1. Open `notebook/DHO-LoRA_full_code.ipynb` in Google Colab and choose a T4 GPU (*Runtime > Change runtime type*).
2. The notebook saves everything to Google Drive under `MyDrive/Q journal materials`. Change `ROOT` in Step 1 to use another folder.
3. Run the **Resume training** cell at the top. It runs Steps 1 to 6 and continues the training after the last saved epoch, so it survives Colab disconnects. Set `MODEL` to `'lora'`, `'unet'` or `'lora_lodo'`.
4. After training, run Steps 7 to 11 one by one for the evaluation and the paper tables.

The scripts in `scripts/` are meant to be run inside the same Colab session, after Steps 1 to 6, because they use its functions and folders.

## Requirements

Colab already has PyTorch, NumPy, OpenCV, SciPy and pandas. The notebook installs `segmentation-models-pytorch` (U-Net) and `nnunetv2` (Step 9d) itself. DINOv2 is loaded with `torch.hub` from `facebookresearch/dinov2` (`dinov2_vitb14_reg`). See `requirements.txt` to run outside Colab.
