# Spec: script options and container for the H&E prediction

Status: APPROVED by the user on 2026-12-29, all three decisions as proposed. **Stage 1 is done and accepted by the user (2026-12-30), commit `0e4efce` of `he_toolbox`, pushed.** **Stage 1b is done and pushed (2026-12-30), commit `66efd1b`.** The fixes in `safe-runs.md` are done and pushed (2026-12-30), commit `438afb3`. **Stage 2a (container on the Mac) passed all its checks on 2026-12-30, see "Result of stage 2a".** **Stage 2b: the workflow is ready and reviewed (2026-12-30), it has not run on GitHub yet.** Stage 2 changed on 2026-12-29 (CUDA image and publishing, agreed by the user in a side chat); decisions 4 and 5 settled the same day: the prediction gets its own private repository `he-compartment-prediction` (new stage 1b). Open: decision 6, needed before the first publish.

`he_toolbox` is public and `he-compartment-prediction` may become public later: no sample names, local paths or personal details in this file or in anything it produces for either repository.

## Goal

`predict_he.py` runs in a read-only container without internet, with the model weights in a folder given on the command line and the tumour cut-off as an option. Proven on the Mac, on the CPU. This prepares the module in tanevskilab/tspc; the module itself is a later spec.

## What must be true

### Stage 1: the script

1. **Weights folder.** `predict_he.py --weights <folder>` takes all three models from this folder, without internet, without the Hugging Face cache, and without writing into it:

   ```
   <folder>/cytoformer/checkpoint.pth
   <folder>/nulite/NuLite_H_exported.pt2
   <folder>/ignite/models/he/nnUNet.../fold_<0-4>/model_best.model
   ```

   If a file is missing, the script stops before it reads the slide and names the file and the command that downloads it. A run that only draws the regions again needs no weights.
2. **Download.** `check_setup.py --weights <folder> --download` fills this folder and skips what is there. `check_setup.py --weights <folder>` only checks it.
   - Checksums are verified: CytoFormer sha256 `e93362f4e894cad5d02cf72d944702f7fd9b95b5fc25eedf01406adf1c7b7ead`, NuLite sha256 `43d6c8288778345febbbea81f68902746415e1845eedd1a2d706cd545c77942b`, IGNITE `models.zip` md5 `31a34306d6045d5ca80becb90b5d51b5`.
   - An interrupted download never leaves a file under its final name.
   - The token comes from `HF_TOKEN` or `hf auth login`. It is never an option, never printed and never saved by our code. Without access to CytoFormer the script names the model page and ends with an error.
3. **Tumour cut-off.** `--tumour-cut`, default 0.0012, still defined in one place. It applies to both averages of the tumour/healthy rule. Values outside 0 to 1 are refused. The value used is printed and saved in `<slide>_summary.json`. On a finished slide a new value only draws the regions again. `redraw.sh` passes the option on.
4. **Batch size.** `--batch-size` = nuclei per CytoFormer batch, default as now (64 on CUDA, otherwise 16). NuLite gets a quarter of it, which is the ratio used now.
5. **NuLite is pinned** to revision `4d4b7bb3195870d2869fd9d9bd77c65235145819`, the one all results so far were made with, also without `--weights`.
6. **One folder is enough.** A copy of `pipeline/` alone, without `common/` and `approaches/`, runs `predict_he.py`, `check_setup.py` and `geojson_to_mif.py`. The prediction does not need matplotlib, and our code does not import pyyaml (corrected 2026-12-30: `timm` needs it and pip installs it with `timm`).
7. **`requirements.txt` can be installed with pip.** It can't now: `opencv-python-headless==4.13.0` does not exist on PyPI (found 2026-12-29).

### Stage 1b: the new repository

**Who does what (user, 2026-12-29):** the session in `he_toolbox` finishes stage 1 and, once the user has accepted it, writes `specs/handover.md`. The private repository exists and is cloned (2026-12-29, one commit with only a `README.md`, which this stage replaces). It lies in the `tspc_pipeline` workspace, not next to `he_toolbox`. A new session in the folder `he-compartment-prediction` does this stage and stage 2.

- The files come from commit `0e4efce` of `he_toolbox`; the first commit of `he-compartment-prediction` names it.
- **The handover** says: the result of stage 1 and what is open, the user's decisions and working rules, the rule about the Docker images of the VALIS work, and where the reference results, the weights and the evidence are. It uses relative paths and the names biopsy A, B and C only, because it ends up in a repository that may become public.
- The downloaded weights lie in `he_toolbox/outputs/pipeline_container/weights/` (git-ignored).
- This spec and the handover move to `he-compartment-prediction/specs/`. The link in `PLAN.md` of `he_toolbox` is changed accordingly.
- The new session keeps its specs in its own `specs/` and its results in its own git-ignored `outputs/`. The folders `specs/` and `validation/` of the workspace belong to the VALIS session and are not touched.
- Before the first commit it asks the user whether to work on `main` or on a branch.
- The new session reads `he_toolbox/outputs/` and the slides named in its `config/local.yaml`, and changes nothing in `he_toolbox` apart from the documents named in check R5.

- It holds the prediction, the download of the weights and the transfer to the mIF: `predict_he.py`, `check_setup.py`, `geojson_to_mif.py`, the modules they import, and `requirements.txt`. Later also the container recipe and the workflow (stage 2).
- The code files are identical to those in `he_toolbox/pipeline/`.
- Its README explains the use, the options, the outputs, the weights and their licences (non-commercial research only), the main results and the limits (the regions are tissue classes, not the hand-drawn compartments of the mIF analysis; lung only, the cut-off has to be checked for another cohort). The full evidence stays in `he_toolbox`.
- Its README also says that everyone downloads the weights themselves, with their own Hugging Face account and after accepting the CytoFormer terms, and that `cytoformer.py` is our own small wrapper for the network of the CytoFormer authors, with a link to them.
- There is no LICENSE file yet: the licence of our code is still the user's decision.
- From then on the method only changes in `he-compartment-prediction`. `he_toolbox` keeps its copy, so that the benchmark still runs, and its `pipeline/README.md` says that this copy is frozen. The job scripts, `make_sheets.py` and `status.py` stay there as the conda fallback.
- After the copy is checked, three small points of the stage 1 review are the first changes there, all in `check_setup.py`: stop before the other models are downloaded if there is no access to CytoFormer; keep a half-finished download so that the next run continues it; say so clearly if there is no internet.
- tspc later gets a copy of the scripts from a tagged version of `he-compartment-prediction`.

#### Details for the copy (2026-12-30, orchestrator)

They only make the points above exact and change no decision. `TB` is explained in `handover.md`.

- **Tracked files after this step:** `README.md`, `.gitignore`, `specs/handover.md`, `specs/pipeline-container.md` and the 12 files named in the handover in `pipeline/`. Nothing else. The files are taken from commit `0e4efce` itself, not from the working folder.
- **`.gitignore`** covers `outputs/`, `data/` (without `--weights`, IGNITE lies there), weights (as a folder and by file ending), the output folders of the examples in the scripts (`predictions/`, `on_mif/`, because their file names contain sample names), the results by file ending (so that another output folder inside the repository is covered too), `__pycache__/` and `.DS_Store`.
- **README:** in the root. Every number comes from `TB/pipeline/README.md` at `0e4efce` and keeps its meaning. It says what was not tested: CUDA, SLURM, Linux, and a whole slide from start to finish with this version of the code. No relative link leads out of the repository.
- **Comments in the code** that name `common/compare.py`, `pipeline/README.md` or "the README" stay as they are, because R1 asks for identical files. The README says where the comparison code and the full evidence are (`he_toolbox`).
- **R2** only draws the regions again and loads no model. So there is also **R2b:** the box of check 3 on B in full, with `--weights`, `HF_HUB_OFFLINE=1` and an empty `HF_HOME`, on the Mac GPU. Expected: same nuclei, IGNITE map and regions as `TB/outputs/pipeline_container/stage1/check3/after/` (567 nuclei, 29 regions).
- **R3:** `<sample>.geojson` is byte-identical. `<sample>_transfer.json` is identical except for `registrar`, the path of the registration that was used: the expected file names a temporary folder.
- **R4** takes the names to search for from the slide list in `TB/config/local.yaml`, without printing them in any report, and covers the three changed documents of `he_toolbox` too. The search first has to find a name that was put into a scratch file on purpose.
- **Results** of the checks: `outputs/stage1b/`, folders A, B and C, with a `REPORT.md` and logs.
- **Not in this step:** the three points in `check_setup.py`, and any commit.

**Open questions from the review (2026-12-30), for the user.** 1 is now in `safe-runs.md`. 2 goes to the VALIS session together with the script (user, 2026-12-30). 3 is part of the method, no change is proposed. The approved results contain the same behaviour, the copy changed nothing.

1. **`--redo` can lose results.** `predict_he.py` deletes the saved nuclei before it loads the models. If a model is missing and `--weights` is not used, it then crashes, and the nuclei are gone. This holds for all three models: NuLite and CytoFormer are only loaded after IGNITE has finished. The same deletion happens without a warning when a finished slide is run again with another `--crop` or `--fast` into the same folder. Proposal: make sure that all three models are there before anything is deleted, and stop if the folder holds results of another `--crop` or `--fast`, unless `--redo` is given.
2. **`geojson_to_mif.py` does not check that the mIF is the reference image** of the registration. With the H&E as reference it ends normally with wrong coordinates (shown with a simulated registrar). Proposal: stop if the image that is not the reference is not the H&E. Its name has to be the file stem of the crop JSON if only a part was registered (`<slide>_autocrop`), otherwise the name of the slide. VALIS also stores whether an image is RGB, which could be a second check. To be tested on a real cropped registration.
3. **Blood and the 10 µm growth.** The nuclei never overwrite IGNITE's blood, but the growth of the finished epithelium spares only necrosis. About 0.03 of 0.26 mm² (A), 0.03 of 0.65 mm² (B) and 0.002 of 0.05 mm² (C) of the blood become epithelium. This is the method, so there is no proposal to change it. The README says it.

### Stage 2: the container

In the repository `he-compartment-prediction`.


8. It holds the packages at the versions of `requirements.txt`, Python 3.11, and nothing of ours: no code, no weights, no slides, no token, no names or local paths. The code and the weights are mounted. All packages are pinned, also those that pip adds by itself: with `requirements.txt` alone two builds can differ in these.
9. It works with `--network none`, `--read-only`, a writable `/tmp`, and a user id that the image does not know. This stands in for Apptainer, which does not run on the Mac.
10. Nextflow can use it: `bash` and `ps` exist, and no entrypoint swallows the command.
11. One recipe, two images: a build argument selects CPU or CUDA 12.6 (torch 2.10.0 `cu126`). Both have the same package versions apart from the CUDA build of torch and torchvision.
12. A GitHub Actions workflow builds both images for linux/amd64 and publishes them to ghcr.io under the user's own GitHub account, with GitHub's built-in token. It only starts by hand, so a push alone never publishes. It does not publish if one of its checks fails.
13. The first images get a test tag (`0.1.0-rc1-cpu`, `0.1.0-rc1-cuda`). A final tag is only given after one slide ran correctly on a Helix GPU (stage 3).

#### Details for stage 2a (2026-12-30, orchestrator)

They only make the points above exact and change no decision.

- **Files:** `container/` with the recipe, the full list of pinned packages, and one small script that does checks 15, 16 and 18 on an image, so that the workflow of 2b can use the same script. A section "Container" in `README.md`. The code in `pipeline/` does not change. If it has to, the executor stops and reports.
- **The workflow file** is not part of 2a. It comes with 2b, because it can only be tested on GitHub.
- **A builder of our own.** The shared builder of Docker keeps only 20 GB of cache, and the VALIS session already uses 24 GB (2026-12-30). A normal build of ours could make Docker delete their cache by itself. So everything is built with a separate builder with the name `he-compartment-prediction` (driver `docker-container`), and the finished image is loaded into Docker.
- **Base images** are pinned by their digest.
- **Memory:** Docker has 25 GB, one VALIS test needs about 18 GB. Our containers run with `--memory 8g`, so that at worst ours is stopped and not theirs. 8 GB are enough for everything except IGNITE, which needs about 18 GB on the CPU of the Mac (in the container it was 14 GB). So the full run of check 14 gets 20 GB, starts only when no VALIS container is running, and is stopped if one starts while it needs that much.
- **Code for the checks:** `pipeline/` at commit `438afb3`.
- **Results** go to `outputs/stage2a/`. `REPORT.md` there is brought up to date after every check, so that the work can be stopped at any time and continued by someone else.

#### Result of stage 2a (2026-12-30)

Checks 10 to 16 passed. The review found three gaps in `container/check_image.py`, all fixed, and the second review was clean. The orchestrator repeated 12 to 16. The evidence is in `outputs/stage2a/`.

- **The CPU image** is 1.51 GB, with 55 pinned packages. Regions of A, B and C: 459, 1,534 and 945, all equal.
- **Check 14:** the box of B in full gives the same 567 nuclei and 29 regions in the container as on the Mac CPU, with the same class on all 31,823 tissue pixels. The largest difference in the tumour share of a nucleus is 0.000076. Against the GPU of the Mac 99.8% of the pixels are the same, and 2 of 567 nuclei change the side of the cut-off.
- **Not tested:** the CUDA image (only its package list), linux/amd64, Apptainer, a whole slide from start to finish.

Commit `54c3834`.

#### Details for stage 2b (2026-12-30, orchestrator)

They only make points 11 to 13 exact and change no decision. The user started 2b on 2026-12-30.

- **Files:** `.github/workflows/container.yml`, `container/check_image.py`, the section "Container" in `README.md`. The recipe and the package lists only change if a build for linux/amd64 needs it.
- **Started by hand only** (`workflow_dispatch`), with two inputs: the version (default `0.1.0-rc1`) and whether to publish, **which is off by default.** So the first run builds and checks both images without publishing anything, and the publish is a second run after the user's OK.
- **What is published is what was checked:** the same image, not a second build. Nothing is published if any check of either image fails. A tag that exists already is never overwritten.
- **Rights:** only GitHub's built-in token, only `contents: read` and `packages: write`, no other secret. No action of third parties except GitHub's own, pinned by commit.
- **Labels** set at build: the version and the commit.
- **Disk:** GitHub's standard machine guarantees only 14 GB. `check_image.py` may therefore not write a second copy of the image to the disk.
- **Before the push** both variants are built once for linux/amd64 on the Mac with our own builder and checked with `check_image.py`, so that problems show up here and not on GitHub. This runs emulated, so the models are not run.
- **Results** go to `outputs/stage2b/`.
- **What the user does on GitHub:** start the workflow under "Actions", and after the first publish set the package to public in its settings, if decision 6 says so. A new package is private at first. **The repository does not have to be public:** the visibility of the image is separate from it (GitHub's documentation, read on 2026-12-30). A push of a workflow file needs a GitHub login that is allowed to change workflows.
- The repository is private, so the builds count against the free minutes of the account.

**State before the push (2026-12-30).** Both images were built for linux/amd64 on the Mac and pass `check_image.py`: CPU 1.69 GB (0.51 GB to download), CUDA 7.28 GB (3.90 GB), `torch.version.cuda` is `None` and `12.6`. The review was clean. Known points:

- **Disk:** while the CUDA image is checked, Docker itself writes a full copy of it, 14.6 GB in total. So the workflow first deletes the Android tools of the machine, which nothing here uses.
- **First run with publish off:** the step "Look for the two tags" has to say "is free" twice. If GitHub answers "denied" for a package that does not exist yet, that step stops a publish and has to be changed first.
- **A half-finished publish uses up its version:** if the second push fails, the first tag stays, and the next try needs a new number.
- **Keep the repository private until decision 6 is made.** GitHub's documentation is not clear on whether a new package is always private or takes over the visibility of the repository.
- `check_image.py` does not search the build attestations that Docker's newer image store adds. The workflow uses the classic store, which has none.
- After the first publish, the README has to say that the images are published, and whether `docker pull` needs a login.

## What must stay the same

- **The method.** Same regions, classes, numbers and file formats with the default options. No threshold, class name or rule changes.
- **The conda way of running.** Without `--weights` everything works as now (Hugging Face cache and `data/ignite`), and the commands in `pipeline/slurm/README.md` stay valid. It is only the fallback for the cluster, see "Cluster run".
- The scripts in `approaches/` still run and give the same results.
- `outputs/`, `data/`, the slides, the annotations and the conda environments are only read. New results go to `outputs/pipeline_container/`.
- Docker also holds the images of the VALIS work. Everything made here gets the label `he-compartment-prediction`; nothing else is stopped, changed or deleted, and no `docker ... prune`.
- No commit, push, creation of a repository on GitHub, publishing of an image or change in the `tspc` repository without an order from the user. The user is asked before **each** push and before **each** publish.

## Files that may change

In `he_toolbox`:

- `pipeline/`: the Python scripts, new modules, `requirements.txt`, `README.md`, `slurm/redraw.sh`, `slurm/README.md`
- `common/` and `approaches/02_ignite_segmentation`, `04_nulite`, `05_cytoformer`: only to move shared code and adjust imports (decision 1)
- `PLAN.md`, `README.md`: only the lines about this step

In `he-compartment-prediction` (new): everything; `container/` holds the recipe, `.github/workflows/` one workflow for the two images.

## Checks

Biopsies A, B and C are the ones of `pipeline/README.md`. Their approved results are in `outputs/review/1_final_pipeline/`. "Same regions" means: the GeoJSON files are equal except for the random `id` of each region. "Before" is commit `aad9544`.

**Stage 1**

| # | Check | Expected |
|---|---|---|
| 1 | Copy the saved nuclei and IGNITE map of A, B and C to a new folder, run `predict_he.py <slide> --out <copy> --device cpu` | same regions as the approved results (459, 1534 and 945), same summary except times and new entries |
| 2 | The same on A with `--tumour-cut 0.0006`, against the code before with the constant set to 0.0006 in a scratch copy | same regions, and different from those at 0.0012; `tumour_cut` is 0.0006 in the summary |
| 3 | Full run on a small box of B with tumour and healthy epithelium (about 0.5 × 0.5 mm, `--crop`): the code before twice, then the new code, all on the Mac GPU | the first two agree; the new code gives the same nuclei, IGNITE map and regions. If the first two differ, stop and report by how much |
| 4 | Check 3 with `--weights <folder>`, `HF_HUB_OFFLINE=1`, an empty `HF_HOME`, and the folder read-only | same result, nothing written to the folder |
| 5 | `--weights` with one file missing, for each model; `--tumour-cut 0`, `1` and `abc` | clear error, exit code not 0, no output file |
| 6 | `check_setup.py --weights <new folder> --download` once in full (about 5 GB), then again; one damaged file; one run with an empty `HF_HOME` and no token | exit code 0 and all checksums right; the second run downloads nothing; the damaged file is reported; without a token an error that names the model page |
| 7 | `pipeline/` alone copied to an empty folder, in a new environment made with `pip install -r requirements.txt`: check 1 on A, and `check_setup.py --weights <folder>` | same regions, exit code 0, matplotlib not imported, pyyaml not imported by our code |
| 8 | `geojson_to_mif.py` on A in the `valis` environment, before and after | identical files |
| 9 | `run_ignite.py --results-only`, `run_nulite.py --report-only` and `run_cytoformer.py --report-only`, before and after, on a copy of their outputs | same tables |

**Stage 1b**

| # | Check | Expected |
|---|---|---|
| R1 | Compare every code file and `requirements.txt` with `he_toolbox/pipeline/` at commit `0e4efce` | identical |
| R2 | Check 1 on A, B and C, run from `he-compartment-prediction` with `--weights` | same regions |
| R3 | Check 8, run from `he-compartment-prediction` | identical files |
| R4 | Search all files for sample names, local paths, tokens and personal details | nothing found |
| R5 | `git status --short` in `he_toolbox` before and after | only `pipeline/README.md`, `README.md` and `PLAN.md` changed, `specs/` moved |

**Stage 2a: on the Mac**

| # | Check | Expected |
|---|---|---|
| 10 | `docker build` of the CPU variant (linux/arm64) from a clean copy | exit code 0; the installed versions equal `requirements.txt`; image size reported |
| 11 | CUDA variant: pip resolves the pinned versions with `cu126` for linux/amd64, without installing | exit code 0 |
| 12 | `check_setup.py --weights /weights` in the container, with the options below | exit code 0 |
| 13 | Check 1 on A, B and C in the container | same regions |
| 14 | The box of check 3 in the container, against the Mac with `--device cpu` | within decision 2; all differences reported as numbers |
| 15 | `bash -c 'ps && python -c "import torch, cv2, openslide"'` with and without `--entrypoint ""` | exit code 0 |
| 16 | Search the image and its history for our code, weights, tokens, the local user name and local paths | nothing found (the address of the GitHub repository in the image label is fine) |

**Stage 2b: on GitHub, after the user's OK for the push and then for the publish**

| # | Check | Expected |
|---|---|---|
| 17 | The workflow builds both images for linux/amd64 | exit code 0, image sizes reported |
| 18 | In both images, before publishing: the packages import and have the versions of `requirements.txt`; `torch.version.cuda` | `12.6` in the CUDA image, `None` in the CPU image |
| 19 | Checks 15 and 16 in both images | as above |
| 20 | Pull both test tags the way Helix will do it (decision 6) | works |

The container runs on the Mac use:

```bash
docker run --rm --label he-compartment-prediction --network none --read-only --tmpfs /tmp -e HOME=/tmp --user 12345:12345 \
    -v <pipeline copy>:/code:ro -v <weights>:/weights:ro -v <slides>:/slides:ro -v <out>:/out <image> \
    python /code/predict_he.py /slides/<slide> --out /out --crop /out/box.json --weights /weights --device cpu
```

After each stage: a reviewer, then the user. The next stage starts when the one before is accepted.

## Decisions

1 to 5 are decided by the user (2026-12-29), 6 is open.

1. **Where the shared code lives.** Proposal: the parts that the prediction needs move into `pipeline/`, and `approaches/` imports them from there, so every function exists once and the port to tspc is a copy of one folder. Alternative: copies in `pipeline/`, nothing else is touched, but the two versions can drift apart.
2. **When is the container good enough?** The numbers on Linux may differ slightly from the Mac. Proposal for check 14: number of nuclei within 1%, and at least 99% of the tissue pixels with the same class. Anything larger stops the work and is reported.
3. **OpenCV version.** Proposal: `opencv-python-headless==4.13.0.92`, the newest PyPI build of the version we use. Checks 1 and 7 show whether the regions stay the same.
4. **A repository of its own.** The prediction, the recipe and the workflow live in `LukasHats/he-compartment-prediction`, private at first; `he_toolbox` stays the benchmark.
5. **The image name** is `ghcr.io/lukashats/he-compartment-prediction`, like the repository.
6. **OPEN, before the first publish: is the image public while the repository is private?** Proposal: yes. The image holds only open packages, none of our code and no weights, and Helix can then load it without a login. It cannot be made private again. Alternative: private, then every user needs a GitHub token on the cluster and a permission from the owner.

Decided by the user on 2026-12-29 in a side chat: both images from one recipe, CUDA 12.6, build and publish with GitHub Actions under the user's account, test tags first, ask before each push and publish.

Decided by the user on 2026-12-29: the cut-off becomes an option (before: a constant, decision of 2026-12-24); script and container in one spec.

## Cluster run (user, 2026-12-29)

The slides whose mIF is already processed are predicted and registered **with the containers**, this one and the one of VALIS, not with the conda environments. So they are treated like new samples in the finished pipeline, and the run tests the containers.

- The container holds the packages only, so the run still calls `predict_he.py`, but inside the container and from the same commit that goes into tspc.
- The run therefore waits for the CUDA image of stage 2b. Stage 3, with its own spec: one slide on a Helix GPU with the test tag (biopsy A, compared with the Mac), then the final tag, then all slides.
- `he_embedding_to_mif.py` of the analysis repository is still experimental and is not part of any container.

## For the Nextflow module (user, 2026-12-29; its own spec later)

- Only one session at a time changes `tspc`. The H&E comes in as a new column `he` in the sample sheet, added only when that part of the pipeline is built (user, 2026-12-30, noted by the VALIS session).
- **Weights are per person.** Everyone who uses the pipeline downloads them on the first run into a folder of their own, with their own token, after accepting the CytoFormer terms. There is no shared group folder, and the image holds no weights. Later runs reuse the files and need no token.
- The token is a Nextflow secret (`HF_TOKEN`) that only the download step gets.
- Without a token or without access the run stops with a message that names the CytoFormer model page, before the other models are downloaded: files of a failed step are not kept.
- Untested: whether the Helix compute nodes have internet, and whether the secret reaches a step that runs in Apptainer. Fallback: `check_setup.py --weights <folder> --download` once on the login node.

## Not here

- The CUDA image on a GPU: whether it works on Helix, its speed and memory. Known after the first run in January.
- Apptainer itself.
- The Nextflow modules and the H&E column of the sample sheet, see "For the Nextflow module".
- When `he-compartment-prediction` becomes public: still the user's decision. An email to the CytoFormer authors (whose licence forbids passing the software on and claims programs based on it) is optional and holds nothing up (user, 2026-12-29).
- Other organs: IGNITE is a lung model and we use CytoFormer's lung head.

## Assumptions

- The Mac account still has access to CytoFormer on Hugging Face (needed for check 6).
- The container runs do not overlap with large VALIS runs: Docker has about 25 GB of memory in total, and one VALIS test needs about 18 GB.
- CUDA 12.6 works with the Helix driver. Expected, because a comment in the tspc recipe `sopa_cellpose_gpu` says that a CUDA 12.4 build of torch works there, but not tested. If not, the build argument changes and the images are built again.
- The CUDA image fits on the disk of a GitHub build machine. If not, the executor stops and reports.
- A new package on ghcr.io is private until the user changes that by hand. Storing container images there is free at the moment, also private ones (GitHub's documentation, 2026-12-29).
- Builds in a private repository count against the free build allowance of the GitHub account. The executor reports how much one build uses.
- As long as `he-compartment-prediction` is private, getting the code on Helix needs a GitHub login there.
- How long the box takes on the CPU is not known. If it is more than a few hours, the executor takes a smaller box and says so.
