# PARDA: A Perceive–Act–Reflect–Distill Agent for Source-Free Unsupervised Domain Adaptation

PARDA is an agent framework for **source-free unsupervised domain adaptation (SFUDA)** in medical image segmentation. It combines unlabeled target images, organ names, frozen segmentation foundation models, a vision-language model (VLM), and a pretrained source checkpoint to curate a target dataset and train an adapted nnUNet student.

**Paper:** *IEEE Transactions on Medical Imaging*, 2026. DOI: [10.1109/TMI.2026.3744091](https://doi.org/10.1109/TMI.2026.3744091).

![Figure 3. Detailed illustration of PARDA.](Figure3_Detail_Illustration.png)

*Figure 3: (a) PARDA obtains reliable pseudo-labels by automating Perception, Action, and Reflection, then uses them to build a target-domain dataset for knowledge distillation. (b) Perception criteria used to analyze target-domain characteristics. (c) Reflection criteria used to evaluate pseudo-label reliability.*


## Method

1. **Perceive:** inspect target images, identify domain characteristics, construct organ prompts, and select a pseudo-labeling strategy and preprocessing settings.
2. **Act:** generate pseudo-labels with BiomedParse or with the BiomedParse + SAM3 dual-expert strategy selected by Perception.
3. **Reflect:** assess anatomical plausibility, boundary precision, morphological consistency, and false positives. Each criterion receives an explanation and a score from 1 to 10. Rejected samples undergo tool-based refinement and reassessment, with at most five refinement attempts after the initial assessment.
4. **Distill:** retain accepted image–label pairs and fine-tune an nnUNet student initialized from the complete source network, including its segmentation heads.

Reflection uses `ACCEPT` and `REJECT` decisions. Each rejected sample continues until acceptance or exhaustion of its refinement budget, independently of the dataset's overall rejection rate.

| Refinement tool | Operation |
|---|---|
| `ZoomSAM3` | Crop label regions with a margin, re-segment with SAM3, and restore masks to their original coordinates. |
| `CLAHE` | Enhance local contrast and re-segment with SAM3 using the current labels and organ prompts. |
| `TopologyCleaner` | Remove unwanted connected components according to expected component counts. |
| `SymmetryChecker` | Use paired organs to construct a contralateral region prior and re-segment the incomplete side with SAM3. |

Refinement preserves unprocessed classes and keeps the input label when an operation fails or returns nothing for a class. Reflection reassesses the result after each attempt.

## Repository layout

| File | Purpose |
|---|---|
| [Agent_Base.py](Agent_Base.py) | CLI entry point and four-stage orchestration |
| [Perception.py](Perception.py) | Domain analysis, organ prompts, and adaptation plans |
| [Action.py](Action.py) | Pseudo-label generation, dataset construction, and refinement |
| [Reflection.py](Reflection.py) | Pseudo-label assessment and refinement planning |
| [Prompts.py](Prompts.py) | Perception and Reflection prompt templates |
| [Toolbox.py](Toolbox.py) | Segmentation wrappers and refinement tools |
| [nnUNet2BiomedParse.py](nnUNet2BiomedParse.py) | Target-image conversion for BiomedParse |
| [Knowledge_Distillation.py](Knowledge_Distillation.py) | nnUNet preprocessing and training orchestration |
| [train_student.py](train_student.py) | Full source-network initialization and the 300-epoch student budget |
| [scripts/evaluate.py](scripts/evaluate.py) | Dice and average surface distance evaluation |
| [requirements.txt](requirements.txt) | Core Python dependencies |
| [.env.example](.env.example) | Endpoint and backend configuration template |
| [CITATION.cff](CITATION.cff) | Citation metadata |
| [LICENSE](LICENSE) | MIT license |

## Installation

Use a Python 3.10 or 3.12 environment compatible with the BiomedParse 3D backend and a CUDA-enabled PyTorch installation.

```bash
python -m pip install -r requirements.txt
```

Install a PyTorch wheel matching your CUDA version separately if needed. The following components are external dependencies and are not vendored by this repository:

- BiomedParse 3D for NIfTI inputs;
- native RGB BiomedParse for PNG inputs;
- SAM3 for dual-expert inference and refinement;
- nnUNet v2 for preprocessing, training, and inference.

SAM3 and native RGB BiomedParse run in separate Python environments. nnUNet can also use a separate environment through `--nnunet-env`. Use backend revisions compatible with the supplied checkpoints; this release does not pin their versions. If your VLM endpoint uses a SOCKS proxy, install `httpx[socks]` in the agent environment.

### Environment configuration

Copy [.env.example](.env.example) to `.env.local`, edit the paths and endpoint, and load it in the shell that launches the agent. `.env.local` is ignored by Git and must not be committed.

```bash
cp .env.example .env.local
source .env.local
```

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | VLM endpoint API key; required |
| `OPENAI_BASE_URL` | OpenAI-compatible base URL, including `/v1`; required unless `--base-url` is passed |
| `OPENAI_MODEL` | VLM model name; code default is `Qwen3-VL-32B-Instruct` |
| `BIOMEDPARSE3D_ROOT` | BiomedParse 3D repository; required for NIfTI inference |
| `BIOMEDPARSE2D_ROOT` | Native RGB BiomedParse repository; required for PNG inference |
| `BIOMEDPARSE2D_PYTHON` | RGB BiomedParse Python executable |
| `BIOMEDPARSE2D_CHECKPOINT` | Native RGB 2D checkpoint |
| `SAM3_ROOT` | SAM3 repository; required for dual-expert inference and refinement |
| `SAM3_PYTHON` | SAM3 Python executable |
| `nnUNet_raw` | Writable nnUNet raw directory; set explicitly so outputs are not written beside the target data |
| `nnUNet_preprocessed` | Writable nnUNet preprocessed directory; required for distillation |
| `nnUNet_results` | Writable nnUNet results directory; required for distillation |

The VLM endpoint must support image inputs and the OpenAI-compatible Chat Completions API. Subprocesses inherit the exported environment variables.

## Target data

Provide the target **training split** in nnUNet format:

```text
Dataset125_Target/
├── dataset.json
└── imagesTr/
    ├── case001_0000.nii.gz
    └── case002_0000.nii.gz
```

Example `dataset.json` for single-modality CT with three target organs:

```json
{
  "channel_names": {"0": "CT"},
  "labels": {"background": 0, "Liver": 1, "Left Kidney": 2, "Right Kidney": 3},
  "numTraining": 2,
  "file_ending": ".nii.gz"
}
```

`labels` defines class names and IDs; a `labelsTr` directory is unnecessary. For NIfTI inputs, supply the selected modality as channel `_0000`. For PNG inputs, use `case001_0000.png`, set `file_ending` to `.png`, and describe the channels correctly in `channel_names`, for example `{"0": "R", "1": "G", "2": "B"}` for RGB.

For distillation, source and target channel counts and label IDs must match. List `--targets` in the source label order. The prompt-to-label mapping is validated against the target `dataset.json`, but class-name semantics are not compared with the source checkpoint; the caller must ensure that each ID has the same meaning in both datasets.

The caller supplies the train/test split. The agent adapts only `imagesTr` and does not create or access a held-out test split. For paper-level experiments, use the split specified by the paper.

## Run

```bash
python Agent_Base.py \
  --target-data /path/to/Dataset125_Target \
  --targets 'Liver,Left Kidney,Right Kidney' \
  --source-checkpoint /path/to/source/checkpoint_final.pth \
  --biomedparse-checkpoint /path/to/biomedparse_3D_AllData_MultiView_edge.ckpt \
  --sam3-checkpoint /path/to/sam3.pt \
  --nnunet-env /path/to/nnunet/environment \
  --result-dir ./Agent-Result \
  --gpus 0
```

Key options:

- `--model`: VLM model name or endpoint alias; defaults to `OPENAI_MODEL` or `Qwen3-VL-32B-Instruct`.
- `--base-url`: overrides `OPENAI_BASE_URL`.
- `--vlm-max-tokens`: output budget for each VLM call; default is 4096. Reasoning endpoints may consume this budget before returning JSON, so increase it when necessary.
- `--disable-thinking`: sends `chat_template_kwargs.enable_thinking=false` for compatible local Qwen endpoints.
- `--skip-distillation`: runs pseudo-label generation and the complete reflection/refinement loop without training a student; `--source-checkpoint` is then optional.
- `--biomedparse-checkpoint`: BiomedParse 3D checkpoint. Set `BIOMEDPARSE2D_CHECKPOINT` for native RGB 2D inference.
- `--nnunet-env`: nnUNet environment directory; if omitted, nnUNet executables are taken from the current environment.
- `--gpus`: comma-separated GPU IDs; default is `0`.

Pseudo-label-only run:

```bash
python Agent_Base.py \
  --target-data /path/to/Dataset125_Target \
  --targets 'Liver,Left Kidney,Right Kidney' \
  --biomedparse-checkpoint /path/to/biomedparse_3D_AllData_MultiView_edge.ckpt \
  --sam3-checkpoint /path/to/sam3.pt \
  --skip-distillation \
  --result-dir ./Agent-Result \
  --gpus 0
```

## Evaluation

The agent writes accepted pseudo-labels to the constructed dataset, not test-set predictions. Run nnUNet inference on the held-out test split, then evaluate the predictions against ground truth:

```bash
python scripts/evaluate.py \
  --pred-dir /path/to/nnUNet_predictions \
  --gt-dir /path/to/Dataset125_Target_test/labelsTs \
  --dataset-json /path/to/Dataset125_Target_test/dataset.json \
  --output evaluation.json
```

The script reports per-case and per-class Dice and ASD. NIfTI ASD is reported in millimetres using image spacing; PNG ASD uses pixel units. Predictions and ground truth must contain the same cases and matching shapes and spacing.

Labels that are empty in both prediction and ground truth are skipped. A missed foreground label has Dice 0. ASD is `N/A` when either mask is empty.

## Settings and reproducibility

| Setting | Code value |
|---|---|
| Default VLM | `Qwen3-VL-32B-Instruct` |
| VLM temperature / maximum output tokens | `0.1` / `4096` |
| Dual-expert agreement | Mean 3D Dice ≥ 0.5 → BiomedParse-priority merge; otherwise BiomedParse only |
| Refinement budget | Five attempts per rejected sample after the initial assessment |
| Source checkpoint | Caller-supplied; the paper uses 500-epoch source models, but the code does not verify checkpoint epoch |
| Student distillation | 300 epochs, Dice + Cross-Entropy loss |
| Default GPU | `0` |
| Initial low-contrast enhancement | CLAHE when Perception's contrast rating is ≤ 3; clip limit 2.0 |
| CLAHE refinement default | Clip limit 3.0, grid 8×8 |

**Paper–code alignment:** The manuscript defines dual-expert agreement through a CoT-based structural-consistency indicator; this implementation uses mean per-label 3D Dice with a 0.5 threshold and BiomedParse-priority fusion. These are methodological differences, not merely alternative parameter settings.

Preprocessing uses the source checkpoint's network architecture, patch size, and batch size while retaining target normalization and spacing. Incompatible source weights fail explicitly. A checkpoint path alone does not establish its training provenance.


## Outputs

The agent returns the path of a generated `DatasetXXX_*_PARDA` under `nnUNet_raw`. It contains the original target images and accepted pseudo-labels, with `dataset.json` updated to the retained sample count. Distillation fails if no accepted samples remain.

The result directory contains timestamped adaptation plans, logs, pseudo-label working files, visual assessment images under `reflection_check_images/`, and rejected or unassessed samples under `excluded_cases/`. Plans record criterion scores, decisions, refinement operations, attempts, retained/excluded cases, and the stopping reason. Student preprocessing and training outputs use `nnUNet_preprocessed` and `nnUNet_results`.

## Citation

Please cite the paper:


```bibtex
@article{shi2026parda,
  title   = {PARDA: A Perceive-Act-Reflect-Distill Agent for Source-Free Unsupervised Domain Adaptation},
  author  = {Shi, Yulong and Li, Shijie and Li, Ziyi and Qi, Lin and Qi, Shouliang and Liu, Ting and Qian, Wei},
  journal = {IEEE Transactions on Medical Imaging},
  year    = {2026},
  doi     = {10.1109/TMI.2026.3744091}
}
```

## Acknowledgements

This implementation builds on BiomedParse, SAM3, nnUNet v2, and OpenAI-compatible VLM endpoints. Please follow the licenses and citation requirements of those projects and of the source datasets.
