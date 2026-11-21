# PARDA: Perceive–Act–Reflect–Distill

PARDA is an agent framework for **source-free unsupervised domain adaptation (SFUDA)** in medical image segmentation. It uses unlabeled target images, organ names, frozen segmentation foundation models, a vision-language model (VLM), and a pretrained source checkpoint to build a curated target dataset and train an adapted nnUNet student.

Target ground-truth masks are not required or read during adaptation. The implementation supports 3D NIfTI volumes and 2D PNG images, including native RGB inputs.

This repository implements the method in *PARDA: A Perceive–Act–Reflect–Distill Agent for Source-Free Unsupervised Domain Adaptation* (IEEE Transactions on Medical Imaging, manuscript under review).

## Method

1. **Perceive:** inspect target images, identify domain characteristics, construct organ prompts, and select a pseudo-labeling strategy and preprocessing settings.
2. **Act:** generate pseudo-labels with BiomedParse, or with the BiomedParse + SAM3 dual-expert strategy selected by Perception. For the dual-expert strategy, the mean 3D Dice between the two predictions is used as the agreement indicator: agreement at or above 0.5 triggers union fusion, otherwise the BiomedParse prediction is kept. This Dice-based agreement implements the consensus indicator used in the paper.
3. **Reflect:** assess anatomical plausibility, boundary precision, morphological consistency, and false positives. Each criterion receives an explanation and a score from 1 to 10. Rejected samples undergo tool-based refinement and reassessment, with at most five attempts per sample.
4. **Distill:** retain accepted image–label pairs and fine-tune an nnUNet student initialized from the complete source network, including its segmentation heads.

Reflection uses two decisions: `ACCEPT` and `REJECT`. Acceptance follows the VLM rubric rather than a weighted score cutoff. Each rejected sample continues until acceptance or exhaustion of its refinement budget, independently of the dataset's overall rejection rate.

| Refinement tool | Operation |
|---|---|
| `ZoomSAM3` | Crop label regions with a 10-pixel margin, re-segment with SAM3, and restore the masks to their original coordinates. |
| `CLAHE` | Enhance local contrast and re-segment with SAM3 using the current label's boxes and organ prompts. |
| `TopologyCleaner` | Remove unwanted connected components according to the expected component counts. |
| `SymmetryChecker` | Use paired organs to construct a contralateral region prior and re-segment the incomplete side with SAM3. |

Refinement preserves unprocessed classes and keeps the input label when an operation fails or returns nothing for a class, so a failed re-segmentation cannot erase an existing pseudo-label. Reflection reassesses the result after each attempt. Symmetry refinement uses an estimated body midline and mirrored regions; oblique or strongly asymmetric anatomy may require more accurate registration.

## Repository layout

| File | Purpose |
|---|---|
| [Agent_Base.py](Agent_Base.py) | CLI entry point and orchestration of the four stages |
| [Perception.py](Perception.py) | Domain analysis, organ prompts, and adaptation plans |
| [Action.py](Action.py) | Segmentation strategy execution, dataset construction, and refinement |
| [Reflection.py](Reflection.py) | Pseudo-label assessment and refinement recommendations |
| [Prompts.py](Prompts.py) | Perception and Reflection prompt templates |
| [Toolbox.py](Toolbox.py) | Segmentation wrappers and refinement tools |
| [nnUNet2BiomedParse.py](nnUNet2BiomedParse.py) | Image conversion for BiomedParse without target labels |
| [Knowledge_Distillation.py](Knowledge_Distillation.py) | nnUNet preprocessing and training orchestration |
| [train_student.py](train_student.py) | Source initialization and the 300-epoch student training budget |
| [scripts/evaluate.py](scripts/evaluate.py) | Dice and average surface distance (ASD) evaluation |
| [requirements.txt](requirements.txt) | Core agent dependencies |
| [.env.example](.env.example) | Backend and endpoint configuration template |

## Setup

Run the agent in a Python environment compatible with the BiomedParse 3D backend and CUDA-enabled PyTorch. Python 3.10 and 3.12 are tested.

```bash
python -m pip install -r requirements.txt
```

Install a PyTorch wheel matching your CUDA version separately if needed. Install BiomedParse 3D, native RGB BiomedParse for PNG inputs, SAM3, and nnUNet v2 with their respective dependencies and model checkpoints. SAM3 and RGB BiomedParse run in separate Python environments; nnUNet can also use a separate environment through `--nnunet-env`. If your endpoint connection uses a SOCKS proxy, install `httpx[socks]` in the agent environment.

**Configure backend paths through environment variables before running.** Copy [.env.example](.env.example) to `.env.local`, edit the paths and endpoint, then load it in the shell that launches the agent. Subprocesses inherit these settings.

| Variable | Purpose | Default |
|---|---|---|
| `OPENAI_API_KEY` | VLM endpoint API key | Required |
| `OPENAI_BASE_URL` | OpenAI-compatible base URL, including `/v1` | Required unless `--base-url` is passed |
| `OPENAI_MODEL` | Default VLM model name | `Qwen3-VL-32B-Instruct` |
| `BIOMEDPARSE3D_ROOT` | BiomedParse 3D repository | `BiomedParsev2/` under this repository |
| `BIOMEDPARSE2D_ROOT` | Native RGB BiomedParse repository | `BiomedParse/` under this repository |
| `BIOMEDPARSE2D_PYTHON` | RGB BiomedParse Python executable | Current Python executable |
| `BIOMEDPARSE2D_CHECKPOINT` | Native RGB 2D checkpoint | `biomedparse_v1.pt` under `BIOMEDPARSE2D_ROOT` |
| `SAM3_ROOT` | SAM3 repository | `sam3/` under this repository |
| `SAM3_PYTHON` | SAM3 Python executable | Current Python executable |
| `nnUNet_raw` | Writable nnUNet raw data directory | Required for distillation |
| `nnUNet_preprocessed` | nnUNet preprocessed directory | Required for distillation |
| `nnUNet_results` | nnUNet training results directory | Required for distillation |

```bash
source .env.local
```

The endpoint must support image inputs and the OpenAI-compatible Chat Completions API. `nnUNet_raw` is writable because the agent creates a separate adaptation dataset there. Weights, datasets, and backend environments are supplied separately.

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

`labels` defines class names and IDs; a `labelsTr` directory is unnecessary. For NIfTI inputs, supply the selected modality as channel `_0000`. For PNG inputs, use `case001_0000.png`, set `file_ending` to `.png`, and describe the image channels correctly in `channel_names` (for RGB, `{"0": "R", "1": "G", "2": "B"}`). PNG images retain their color through inference, refinement, and student dataset construction.

For distillation, source and target input channel counts, class IDs, and class meanings must match. List `--targets` in the source label order; the prompt-to-label mapping is validated against `dataset.json` before inference, for both NIfTI and PNG inputs. The caller supplies the paper's 8:2 train/test split; the pipeline adapts only `imagesTr` and does not create or access a held-out test split.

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

- `--model` selects the VLM model name or endpoint alias; it defaults to `OPENAI_MODEL`, or `Qwen3-VL-32B-Instruct` if unset.
- `--base-url` overrides `OPENAI_BASE_URL`.
- `--vlm-max-tokens` sets the output budget for each Perception and Reflection call. The paper's protocol uses 4096, which is the default. Reasoning models spend part of that budget on a hidden chain of thought before the answer, so 4096 can return an empty answer and every sample then fails assessment; raise this budget (or select a model that answers directly) for such endpoints.
- `--disable-thinking` sends `chat_template_kwargs.enable_thinking=false` to the VLM endpoint. It is intended for locally served Qwen models, which otherwise emit a long chain of thought and can exhaust the answer budget.
- `--skip-distillation` runs pseudo-label generation and the complete reflection/refinement loop without training a student; `--source-checkpoint` is then optional.
- `--biomedparse-checkpoint` specifies the 3D checkpoint. Set `BIOMEDPARSE2D_CHECKPOINT` for the native RGB 2D checkpoint.
- `--nnunet-env` selects the nnUNet environment directory; if omitted, training uses executables from the current environment.

For a pseudo-label-only smoke run:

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

The agent writes accepted pseudo-labels to the constructed dataset, not test-set predictions. To evaluate an adapted student, run nnUNet inference on the held-out test split and compare predictions with ground truth:

```bash
python scripts/evaluate.py \
  --pred-dir /path/to/nnUNet_predictions \
  --gt-dir /path/to/Dataset125_Target_test/labelsTs \
  --dataset-json /path/to/Dataset125_Target_test/dataset.json \
  --output evaluation.json
```

The script reports per-case and per-class Dice and ASD (in millimetres for NIfTI images, using the image spacing). Cases where both prediction and ground truth are empty for a label are skipped; labels absent from either side are handled as documented in the paper (Dice 0 for a missed foreground, ASD N/A for an empty prediction).

## Settings and reproducibility

| Setting | Value |
|---|---|
| Default VLM | Qwen3-VL-32B-Instruct |
| VLM temperature / maximum output tokens | 0.1 / 4096 (`--vlm-max-tokens`) |
| Dual-expert agreement | Mean 3D Dice ≥ 0.5 → union fusion; otherwise BiomedParse only |
| Refinement budget | Five attempts per rejected sample after the initial assessment |
| Source checkpoint | 500-epoch source model supplied by the caller |
| Student distillation | 300 epochs, Dice + Cross-Entropy loss |
| Default GPU | 0 |
| Initial low-contrast enhancement | CLAHE when Perception's contrast rating is ≤3; clip limit 2.0 |
| CLAHE refinement default | Clip limit 3.0, grid 8×8 |

Preprocessing uses the source checkpoint's network architecture, patch size, and batch size while retaining target normalization and spacing. Incompatible source weights fail explicitly. The source checkpoint determines the student architecture and parameter count; a checkpoint path alone cannot establish its training provenance.

The paper reports 13 adaptation directions and 24 anatomical targets:

| Group | Directions | Targets |
|---|---|---|
| Abdomen | AMOS MR→CT, AMOS CT→MR | 15 abdominal organs |
| Brain | BraTS T1n→T2w, T2w→T1n, T1c→T2f, T2f→T1c | ET, TC, SNBH, RC |
| Cardiac | CAMUS US→MR, MR→US | LV, MYO |
| Polyp | Kvasir→CVCDB, CVCDB→Kvasir | Polyp |
| Fundus | RIGA→BASE1, RIGA→BASE2, RIGA→BASE3 | OD, OC |

The repository contains the method implementation, not a benchmark harness. Dataset download automation, baseline methods, and source-model training are not included. Exact table reproduction requires the paper's target split, source checkpoints, and VLM configuration.

## Outputs

The agent returns the path of a generated `DatasetXXX_*_PARDA` under `nnUNet_raw`. It contains original target images and the accepted pseudo-labels, with `dataset.json` updated to the retained sample count. Distillation fails explicitly if no accepted samples remain.

The result directory contains timestamped adaptation plans, logs, pseudo-label working files, visual assessment images under `reflection_check_images/`, and rejected or unassessed samples under `excluded_cases/`. Plans record criterion scores, decisions, refinement operations, attempts, retained/excluded cases, and the stopping reason. Original input images are preserved. Student preprocessing and training outputs use `nnUNet_preprocessed` and `nnUNet_results`.

## Limitations

- Perception and Reflection depend on the VLM endpoint; performance varies with the VLM backend and its vision quality.
- Dual-expert agreement is computed from Dice, as described above, rather than a separate VLM consensus call.
- Symmetry refinement uses an estimated midline; strongly oblique or asymmetric anatomy may need registration-based refinement.
- The current pipeline assumes the required target modalities are present and does not address missing or heterogeneous modalities.
- This is research software, not a clinical device.

## Citation

If you use this repository, please cite the paper. The metadata is also available in [CITATION.cff](CITATION.cff).

```bibtex
@article{shi2026parda,
  title   = {PARDA: A Perceive-Act-Reflect-Distill Agent for Source-Free Unsupervised Domain Adaptation},
  author  = {Shi, Yulong and Li, Shijie and Li, Ziyi and Qi, Lin and Qi, Shouliang and Liu, Ting and Qian, Wei},
  journal = {IEEE Transactions on Medical Imaging},
  year    = {2026}
}
```

Update the entry with the DOI and volume/pages after publication.

## License

Released under the MIT License; see [LICENSE](LICENSE). This license does not grant rights to third-party model weights, datasets, or backend repositories.

## Acknowledgements

This implementation builds on BiomedParse, SAM3, nnUNet v2, and Qwen3-VL. Please follow the licenses and citation requirements of those projects and of the source datasets.
