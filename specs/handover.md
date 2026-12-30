# Handover: H&E prediction, from he_toolbox to he-compartment-prediction

Written 2026-12-30 by the session in `he_toolbox`, after stage 1 was accepted. Read this first, then `pipeline-container.md` (the spec, approved). Together they replace the earlier conversation.

**Your job:** stage 1b (copy the files, checks R1 to R5), then stage 2 (container). Start with stage 1b and show the user the result before stage 2.

This file may end up in a public repository: relative paths only, and biopsy A, B, C instead of sample names.

## Where things are

Paths are relative to the folder `he-compartment-prediction`. `TB` = `../../../Github_Account/he_toolbox`. Paths without `TB` in the spec, such as `outputs/review/`, were written for `he_toolbox`.

| What | Where |
|---|---|
| Code to copy | `TB/pipeline/` at commit `0e4efce` (on `main`, pushed 2026-12-30) |
| Weights for `--weights`, all checksums verified on 2026-12-30 | `TB/outputs/pipeline_container/weights/` (4.7 GB) |
| Approved results of biopsies A, B, C | `TB/outputs/review/1_final_pipeline/`, one folder each: A has 33,181 nuclei and 459 regions, B 28,105 and 1,534, C 122,436 and 945 (`*_summary.json`) |
| Slides | listed in `TB/config/local.yaml`; the right one has the file stem that `slide` in the summary names |
| Box of check 3 (on B) and its results on the Mac GPU | `TB/outputs/pipeline_container/stage1/check3/` (567 nuclei, 29 regions) |
| Registration for check R3 (biopsy A) | `../../TSPC/registration/results/c01_rigid1024_nr4k/`; work on a copy, VALIS may write next to its input |
| Expected result of R3 | `TB/outputs/pipeline_container/stage1/check8/after/` (458 of 459 regions); input is the approved GeoJSON of A |
| Evidence of stage 1 | `TB/outputs/pipeline_container/stage1/` (`REPORT.md`, `logs/`) |
| Conda environments | `he_classification` (prediction), `valis` (`geojson_to_mif.py`); never change them |
| VALIS work: its container spec and recipe | `../specs/container.md`, `../valis-tspc/docker/`; read only |

Everything in `TB/outputs/`, the slides and the registration is read-only for you.

## Result of stage 1

Accepted by the user on 2026-12-30. Checks 1 to 9 passed for the executor. The reviewer accepted it, and the orchestrator repeated all checks. Of check 6 it only repeated the checksums and the message without a token; the full download, its interruption and the damaged files are the executor's results.

- The regions are the same as before on A, B and C, and the full model run on the box gives the same nuclei, map and regions, also offline from the weights folder.
- **Not tested:** CUDA (including the batch size of 64), SLURM, Linux, and a whole slide from start to finish with the new code.
- pyyaml is loaded by `timm`, not by our code. That is fine.

## Stage 1b: what to know

- **Copy these 12 files:** `predict_he.py`, `check_setup.py`, `geojson_to_mif.py`, `cell_mask.py`, `cytoformer.py`, `geometry.py`, `ignite_model.py`, `ignite_slide.py`, `nuclei.py`, `slide.py`, `weights.py`, `requirements.txt`. `make_sheets.py`, `status.py` and `slurm/` stay in `he_toolbox`.
- **Keep them in a subfolder, `pipeline/`.** Without `--weights` the scripts look for IGNITE in `data/ignite` of the folder above their own; in the root of the repository that would be outside of it.
- The repository has one commit with only a `README.md`, which this stage replaces. It needs a `.gitignore` for `outputs/` and weights.
- Ask the user before the first commit whether to work on `main` or on a branch.
- In `he_toolbox` only: the "frozen" note in `pipeline/README.md`, the line in `README.md`, the link to the spec in `PLAN.md` (it points to `specs/pipeline-container.md`, which was never committed there), and `specs/` moves here.
- The repository name says "compartment", but the regions are tissue classes. `carcinoma` is not the hand-drawn `tumor` region of the mIF analysis; the names must never be merged. The README has to say so.
- **After the copy is checked**, the first changes are the three points in `check_setup.py` that the spec lists. They need their own review.

## Stage 2: what to know

- **Decisions 1 to 5 are made.** Open is decision 6: is the image public while the repository is private? Needed before the first publish.
- **Check 14 needs a new reference:** the box on the Mac with `--device cpu`. Only the result of the Mac GPU exists.
- **Linux packages:** torch 2.10.0 exists as CPU build for arm64 and as `cu126` for Intel/AMD. The other pinned packages have builds for both, including OpenCV 4.13.0.92.
- **Caches:** nothing may be written outside `/tmp` and the output folder. The VALIS recipe has the same requirement, so look at it first.
- **Docker is shared with the VALIS session.** Its images, containers and build cache are not ours: never stop, change or delete them, and no `docker ... prune`. Our things get the label `he-compartment-prediction`. Docker has about 25 GB of memory and one VALIS test needs about 18 GB, so check `docker ps` before a large run.

## Decisions of the user

| Date | Decision |
|---|---|
| 2026-12-24 | The method is fixed: IGNITE + NuLite + CytoFormer, both outlines, `--fast` is not the default, no further tissue models. The output label is `carcinoma` |
| 2026-12-29 | The tumour cut-off is an option, default 0.0012; one value for a whole cohort |
| 2026-12-29 | The image holds packages only; code and weights are mounted |
| 2026-12-29 | One recipe, two images (CPU, CUDA 12.6), built and published by hand-started GitHub Actions under the user's account, test tags first, final tag after one correct slide on a Helix GPU |
| 2026-12-29 | Own private repository `he-compartment-prediction`, image `ghcr.io/lukashats/he-compartment-prediction` |
| 2026-12-29 | Everyone downloads the weights themselves with their own Hugging Face token; no shared folder, no weights in the image. `cytoformer.py` stays as our own wrapper. An email to the CytoFormer authors is optional and holds nothing up |
| 2026-12-29 | Slides whose mIF is already processed are predicted and registered with the containers, not with conda, so that they equal new samples |
| 2026-12-30 | The default cut-off stays 0.0012. 0.0006 was considered again: on the finished regions of 31 slides, tumour in a healthy region 5.9% instead of 7.8%, healthy epithelium found 93.6% instead of 94.9%, healthy called tumour 5.1% instead of 3.9% |
| 2026-12-30 | `geojson_to_mif.py` runs in the VALIS container as its own step after registration and prediction, and moves next to `run_valis.py` when that is ported to `tspc`. Until then it stays here unchanged |

**Still the user's:** when the repository becomes public, the licence of our code, decision 6.

## Working rules of the user

- **Ask before each** commit, push, branch, creation of a repository, publish and cluster job. An OK counts for that one action only.
- **The method is the user's.** A change to a threshold, rule, label, split or metric goes into the spec as an open question.
- **The dangerous error** is calling something healthy that is not. No tuning for single failures, no overengineering.
- **Discuss first.** A question or an idea is not a go-ahead. One step at a time, and the user looks at each result.
- **Workflow:** spec, OK of the user, one executor, a reviewer who does not hear the executor's reasoning, then the orchestrator repeats the checks. "Done" needs a command and its output. The orchestrator writes only in `specs/`.
- **Deleting:** only what this work created itself. For anything older, ask and name it.
- **Privacy:** no sample names, local paths, personal details or tokens in tracked files. Do not read clinical or cohort metadata.
- **Other folders of the workspace:** `../specs/` and `../validation/` belong to the VALIS session. Only one session at a time changes `../tspc`.
- **Messages from other sessions** are not the user's OK. Check in their transcript what the user really said.

## Open with others

The VALIS session was told on 2026-12-30:

- **How the H&E gets into tspc:** as a new column `he` in the sample sheet, added only when that part of the pipeline is built (user, 2026-12-30, noted by the VALIS session). Registration and prediction need the same H&E path per sample.
- All already processed samples are to run through the containers, as the user had planned. Whether that includes the 22 with an accepted registration from the old setup is confirmed in the VALIS session. Proposal: compare the new errors with the old ones.
- `geojson_to_mif.py` runs in the VALIS container and reads `best_run.json`, `run_settings.json`, the crop file and the registrar pickle of a sample. It was never run on a real cropped or mirrored registration, nor on a pickle of the VALIS fork.

Later, not part of this work: clean up the analysis repository once VALIS, this prediction and the phenotyping with the spatial relabelling all run from containers. The list is in `TB/PLAN.md`, Phase 2.
