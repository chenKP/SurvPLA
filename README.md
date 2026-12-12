# Pathological Diagnosis Prior Guided Latent Space Alignment for Multimodal Survival Prediction

## Environment

Tested with **Python 3.10**, **PyTorch 2.6 + CUDA 12.4**. A GPU is required (CONCH text encoder + training).

### 1. Create the conda env

```bash
conda create -n surpla python=3.10 -y
conda activate surpla
```

Or from `environment.yml` (PyTorch still installed separately in the next step):

```bash
conda env create -f environment.yml
conda activate surpla
```
### 2. Install CONCH and weights

CONCH is the frozen text encoder.

```bash
pip install git+https://github.com/mahmoodlab/CONCH.git
```

Weights are gated on Hugging Face ([MahmoodLab/CONCH](https://huggingface.co/MahmoodLab/CONCH)). After access is granted:

```bash
mkdir -p model
# download pytorch_model.bin, then:
cp /path/to/pytorch_model.bin ./model/pytorch_model_CONCH.bin
```

Override the path if needed:

```bash
export CONCH_CKPT=/path/to/pytorch_model.bin
# or
python main.py -c configs/Brain-LGG.yaml --conch_ckpt /path/to/pytorch_model.bin
```

## Data layout

Three inputs per cohort, aligned by slide / sample name.

```
data/<COHORT>/
  omics.csv          # genomics + survival labels
  pt_file/           # {sampleName}.pt  WSI patch features
  reports.csv        # diagnostic reports
```

Edit the paths in `configs/*.yaml` (`gene_dir`, `img_dir`, `diagnostic_reports`).

See the [pathology report example](examples/pathology-report/) for a source PDF,
its matching generated summary, a comparison of retained findings and the five prompts.

## Patient-level five-fold splits

Run one cohort at a time. The omics CSV stores the slide barcode in column 2
and the binary event indicator in column 4 (1 for an observed event).
The report CSV contains `sampleID`, `sampleName` and `processedText` in that order.
Each slide needs five report keys, from `{sampleName}_0` to `{sampleName}_4`.

Generate the assignment file without loading a model or a CONCH checkpoint.
This step uses CPU PyTorch, pandas, scikit-learn and PyYAML.

```bash
python dataset.py -c configs/Brain-LGG.yaml --split_seed 48
python -m unittest discover -s tests
```

The loader matches slides with available features and reports, groups them by
the TCGA participant barcode (e.g. `TCGA-XX-0001`), and stratifies the sorted
patient list by event status. Each event class needs at least five patients.
In `results/LGG/folds.csv`, `test_fold` identifies the one fold in which the
slide is held out. All slides from a patient stay together. Predictions remain
per slide. The seed controls the partition independently of report sampling.
Keep the generated file local because it contains participant and slide IDs.

## Train

With the complete model implementation installed, the training entry point
runs all five folds by default. Use `--fold` to select a single fold (0–4).
The model, optimizer and scheduler are initialized separately for each fold.
Each fold writes its own checkpoints, logs, predictions and assignment file
under `fold_0` through `fold_4`. The public model modules currently contain
placeholders. The split command and loader tests above run independently.

```bash
conda activate surpla
python main.py -c configs/Brain-LGG.yaml --gpu_id 0
python main.py -c configs/Brain-LGG.yaml --gpu_id 0 --fold 2
```
## Project layout

```
.
├── main.py                 # training entry
├── model.py                # SurPLA_FusionVAENet
├── dataset.py
├── report_feature.py       # frozen CONCH encoder
├── gene_feature.py
├── vision_feature.py
├── feature_fusion.py
├── betaVAE.py
├── utils.py                # survival losses
├── iAUC.py
├── args.py
├── configs/                # YAML configs (edit paths)
├── model/                  # put pytorch_model_CONCH.bin here
```

## License / third-party

CONCH weights and code follow [MahmoodLab/CONCH](https://github.com/mahmoodlab/CONCH). Request access before redistributing the checkpoint.


