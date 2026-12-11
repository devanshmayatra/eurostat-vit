# EuroSAT Land-Use Classification with Vision Transformers

A PyTorch experiment on 10-class satellite image classification. It compares a 2.72M-parameter ViT trained from scratch with an ImageNet-21k-pretrained ViT-B/16, first as a frozen feature extractor and then with full fine-tuning.

## Results

| Model | Best validation accuracy | Test accuracy | Test loss |
| --- | ---: | ---: | ---: |
| Custom ViT trained from scratch | 91.70% | 90.89% | 0.3683 |
| Pretrained ViT-B/16 with frozen backbone and linear head | 94.89% | — | — |
| Pretrained ViT-B/16 with full fine-tuning | **98.44%** | **98.37%** | **0.0512** |

### Prediction comparison

![Six EuroSAT test images with ground-truth labels and predictions from the scratch and fine-tuned ViTs](assets/eurosat_prediction_comparison.png)

Selected held-out examples show where both models agree, where fine-tuning
corrects a scratch-model error, and where the fine-tuned model still struggles.
On all 2,700 test images, the scratch ViT reached **90.89% accuracy** and the
fine-tuned ViT-B/16 reached **98.37%**.

Full fine-tuning improved validation accuracy by **3.55 percentage points** over the frozen probe. It beat the scratch model by **7.48 percentage points** on the same 2,700 test images, equivalent to 202 additional correct predictions. The scratch and pretrained setups differ in architecture, input resolution, initialization, and training schedule. The frozen-to-fine-tuned comparison measures the gain from the additional fine-tuning stage on the same backbone.

## Dataset and evaluation

[TorchVision EuroSAT RGB](https://docs.pytorch.org/vision/0.23/generated/torchvision.datasets.EuroSAT.html) provides 27,000 RGB images at 64×64. One image-level stratified split with seed 42 assigns 21,600 images to training, 2,700 to validation, and 2,700 to test. Both pipelines reuse the indices in `split_seed42.npz`. The split measures performance on held-out images. Generalization to held-out geographic regions would require a geographic split.

Training uses random horizontal and vertical flips. Validation and test transforms are deterministic. Checkpoints are selected by validation accuracy. The pretrained test result is reported for the validation-selected fine-tuned model.

## Setup

Run these commands in the EuroSAT project directory. The PyTorch wheel command targets a CUDA 12.8 setup.

```bash
conda create -n eurosat-vit python=3.11 pip -y
conda activate eurosat-vit
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers scikit-learn matplotlib tensorboard ipykernel
```

Clone [deep-learning-lab](https://github.com/devanshmayatra/deep-learning-lab) or reuse your local checkout. Use a revision that exposes `image_size` on `minitransformers.vit.VisionTransformer` and includes `mininn.training.fit`. Replace the path below with your checkout’s actual location.

```bash
python -m pip install -e /path/to/deep-learning-lab/DeepVisionLab
python -m ipykernel install --user --name eurosat-vit --display-name "Python (eurosat-vit)"
```

## Run the notebooks

Open the notebooks from the project root and select **Python (eurosat-vit)**.

1. **`01_data.ipynb`** downloads EuroSAT into `data/` and writes the shared split to `split_seed42.npz`.
2. **`02_custom_vit.ipynb`** trains the custom ViT on native 64×64 images with 8×8 patches, 6 blocks, width 192, and 6 attention heads. It uses AdamW at `3e-4` with weight decay `0.05`, label smoothing `0.1`, batch size 128, and 50 epochs. Evaluate the best validation checkpoint on the test split.
3. **`03_pretrained_vit.ipynb`** loads [Google ViT-B/16](https://huggingface.co/google/vit-base-patch16-224-in21k) with 224×224 inputs and a new 10-class head. Train only the head for 5 epochs at `1e-3` with batch size 16. Reload the best probe checkpoint and fine-tune the whole model for 3 epochs with batch size 8, a backbone learning rate of `1e-5`, and a head learning rate of `1e-4`. Both stages use AdamW with weight decay `0.01`. Select the pretrained checkpoint on validation and evaluate it on the test split.

Training checkpoints and TensorBoard logs are written under `runs/`. View the training curves with `tensorboard --logdir runs`.