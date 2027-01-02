# H&E → tissue regions, for lung cancer (NSCLC)

One H&E slide in, one GeoJSON file with tissue regions out: carcinoma, healthy epithelium, alveolar tissue, stroma, necrosis and more. A second script moves the regions to a registered mIF image of the neighbouring section.

**Before you use it**
- **Lung only.** IGNITE is a lung model, and we use the lung part of CytoFormer.
- **The regions are tissue classes.** `carcinoma` is not the hand-drawn `tumor` region of the mIF analysis, see [below](#carcinoma-is-not-the-hand-drawn-tumor).
- **Another cohort, scanner or stain:** check the [tumour cut-off](#important-the-tumour-cut-off) first.
- **Non-commercial research only**, because of the licences of the [weights](#weights).

## How it works

1. **IGNITE** segments the tissue (stroma, necrosis, alveolar tissue, muscle, ...).
2. **NuLite** finds the nuclei. Only their positions are used.
3. **CytoFormer** scores every nucleus: tumour, healthy epithelium or other.
4. Everything is put together:
   - **Epithelium** is what either the nuclei or IGNITE outline as epithelium. IGNITE's epithelium is ignored where over 30% of the nuclei are cartilage cells.
   - **Tumour or healthy:** the nuclei decide, averaged over the neighbourhood, so single mislabelled nuclei are outvoted. An area is only healthy if a narrower average does not clearly say tumour. This is the guard against the dangerous error, tumour called healthy.
   - **All other classes** come from IGNITE, with two adjustments: more weight for alveolar tissue, and necrosis that is probably blood clot becomes `blood`. The nuclei never overwrite IGNITE's necrosis and blood.
   - **At the end** the finished epithelium grows by 10 µm, so that it still fits on the next section. This spares necrosis, but can cover a thin edge of blood.

`pipeline/cytoformer.py` is our own small wrapper. The network and its weights are the work of the CytoFormer authors: https://huggingface.co/zhihuanglab/CytoFormer

## Installation

Python 3.11, in an environment of its own:

```bash
pip install -r pipeline/requirements.txt
```

VALIS is only needed for `geojson_to_mif.py`. It stays in its own environment, the two only share files.

**GPU:** needed for whole slides. CytoFormer is the slow part: about 9 nuclei/s on an M3 Pro.

## Weights

The weights are not part of this repository. **CytoFormer must not be passed on to others** (see the terms on its model page), so there is no shared weights folder. Everyone downloads their own copy, with their own Hugging Face account:

1. Accept the CytoFormer terms on the [model page](https://huggingface.co/zhihuanglab/CytoFormer) and wait for access.
2. Run `hf auth login` once with a *read* token, or set `HF_TOKEN`. **Never write the token into a file of this repository.** It is only needed for the download.
3. Download, where there is internet:

```bash
python pipeline/check_setup.py --weights <folder> --download    # about 5 GB, skips what is there
python pipeline/check_setup.py --weights <folder>               # only checks: packages, files, checksums
```

The first download that fails ends the run, with a message that says why. CytoFormer comes first, so without access to it nothing else is loaded. After an interruption, run the same command again: it only loads the rest.

Without a weights folder: `python pipeline/check_setup.py --download` puts IGNITE into `data/ignite`, and CytoFormer and NuLite into the Hugging Face cache.

| | Source | Size | Licence |
|---|---|---|---|
| CytoFormer | [Hugging Face](https://huggingface.co/zhihuanglab/CytoFormer), **access has to be granted** | 2.5 GB | Penn Academic Software License, non-commercial research |
| NuLite | Hugging Face, open | 0.2 GB | Apache 2.0 / CC BY-NC-SA 4.0 |
| IGNITE | [Zenodo 15674785](https://zenodo.org/records/15674785), open | 2.1 GB | none stated for the weights; dataset CC BY-NC-SA 4.0 |

## Prediction

```bash
python pipeline/predict_he.py slide.ndpi --out predictions --weights <folder>
```

OpenSlide has to be able to read the slide, and the file has to contain the pixel size. Otherwise the script stops with an error.

| Option | Meaning |
|---|---|
| `--out <folder>` | where the results go, required |
| `--weights <folder>` | all three models come from this folder, without internet and without writing into it. Without the option: Hugging Face cache and `data/ignite` |
| `--tumour-cut <value>` | cut-off between tumour and healthy epithelium, between 0 and 1, default 0.0012, see [below](#important-the-tumour-cut-off) |
| `--crop <file>` | JSON with `x0`, `y0`, `w`, `h` in level-0 pixels: only this part of the slide is predicted, for example the part that the mIF covers. Needs its own `--out` folder, see below |
| `--fast` | not the default: uses only IGNITE's outline and scores one nucleus per 30 µm inside it. Faster, but misses more healthy epithelium. Needs its own `--out` folder, see below |
| `--redo` | does not reuse the saved nuclei and IGNITE map, computes everything again and replaces the old results |
| `--readers <n>` | threads that read the slide, default 4 |
| `--batch-size <n>` | nuclei per CytoFormer batch, default 64 on CUDA, otherwise 16. NuLite gets a quarter of it. Smaller if the GPU memory is not enough |
| `--device <name>` | `cuda`, `mps` (Mac) or `cpu`; default: the first of these that is there |

**Output**
- `<slide>.geojson`: one annotation per region, in level-0 pixels of the whole H&E slide (also with `--crop`). Opens in QuPath.
- `<slide>_nuclei.csv`: position and probabilities of every scored nucleus.
- `<slide>_ignite.npz`: IGNITE's label map.
- `<slide>_summary.json`: settings (with the tumour cut-off), mm² per class, minutes per step.

**Names of the regions:** `carcinoma`, `healthy_epithelial`, `healthy_alveolar`, `stroma`, `lymphatic_stroma`, `macrophages`, `necrosis`, `blood`, `mucus`, `adipose_tissue`, `cartilage`, `muscle`, `liver`, `keratin`.

The nuclei and the IGNITE map are the slow part. If they are there, a second run only draws the regions again (12 s, no GPU, no weights, same result). A new cut-off can so be applied to finished slides.

**Another `--crop` or `--fast` setting needs another `--out` folder.** In the same folder the script stops and changes nothing, because the saved results can be hours of work. `--redo` replaces them. It also stops if any other result of the slide (nuclei, GeoJSON or summary) is there without the IGNITE map, because the map says which setting they belong to.

Before the script computes or deletes anything, it makes sure that all three models are there. If one is missing, it stops and names the command that downloads it. Without `--weights`, it first tries to download CytoFormer and NuLite itself.

## Container

Two public images with Python and all packages, one for the CPU and one for NVIDIA GPUs. The code and the weights are not in them, they are mounted. Load the one you need, without a login:

```bash
docker pull ghcr.io/lukashats/he-compartment-prediction:0.1.0-rc1-cpu    # 0.5 GB to download, 1.7 GB on the disk
docker pull ghcr.io/lukashats/he-compartment-prediction:0.1.0-rc1-cuda   # 3.9 GB to download, 7.3 GB on the disk, CUDA 12.6
```

`rc` means a test version: it has not run on a GPU yet.

**Both are for linux/amd64 only.** On a Mac with an ARM chip, `docker pull` and `docker run` need `--platform linux/amd64`, and the image runs emulated and slowly. There it is better to [build the CPU image yourself](#building-the-images).

Run it, without internet and with everything read-only except `/tmp` and the output folder:

```bash
docker run --rm --network none --read-only --tmpfs /tmp -e HOME=/tmp --user "$(id -u):$(id -g)" \
    -v <repository>/pipeline:/code:ro -v <weights>:/weights:ro -v <slides>:/slides:ro -v <out>:/out ghcr.io/lukashats/he-compartment-prediction:0.1.0-rc1-cpu \
    python /code/predict_he.py /slides/slide.ndpi --out /out --weights /weights --device cpu
```

With an NVIDIA GPU (**not tested yet**): the `-cuda` image, `--gpus all` and `--device cuda`. Without `--device cuda`, the script uses the CPU without a warning if it does not find the GPU. Docker needs the NVIDIA Container Toolkit for it.

```bash
docker run --rm --gpus all --network none --read-only --tmpfs /tmp -e HOME=/tmp --user "$(id -u):$(id -g)" \
    -v <repository>/pipeline:/code:ro -v <weights>:/weights:ro -v <slides>:/slides:ro -v <out>:/out ghcr.io/lukashats/he-compartment-prediction:0.1.0-rc1-cuda \
    python /code/predict_he.py /slides/slide.ndpi --out /out --weights /weights --device cuda
```

- All paths have to be absolute, and `<out>` has to exist. A file for `--crop` has to lie in a mounted folder.
- The CPU image is for small boxes, and for drawing the regions again from saved nuclei. On a Mac it scored about 0.8 nuclei/s. IGNITE needs about 14 GB of memory in the container on the CPU (about 18 GB on the Mac without one), so give Docker more than 14 GB, better 20.
- **Tested on 2026-12-31:** a small box of biopsy B, on the CPU, in the published CPU image and in a CUDA image built from the same recipe, both for linux/amd64 and emulated on a Mac. Same nuclei and regions as without a container, 2 of 31,823 pixels differ.
- **Not tested yet:** a GPU, Singularity/Apptainer, SLURM, and a whole slide from start to finish in a container.

### On a SLURM cluster

`slurm/predict_he.sh` predicts many slides, one job per slide (**not tested yet**). It needs SLURM and Singularity or Apptainer. The partition and the GPU request at its top are those of our cluster (Helix), change them for another one.

The folders are an example. They should lie in a workspace, not in the home folder:

```
<workspace>/src/he-compartment-prediction/   this repository, with weights/ in it
<workspace>/src/<slurm folder>/              your copy of predict_he.sh, slides.txt, logs/. Jobs are sent from here
<workspace>/src/he_predictions/              the results
```

With these folders, the settings at the top of the script (repository, weights, results, image) need no change.

**Once**, where there is internet (login node). The clone is needed because the image only holds the packages, not our code:

```bash
cd <workspace>/src && git clone https://github.com/LukasHats/he-compartment-prediction.git
mkdir -p <slurm folder>/logs he-compartment-prediction/weights    # without logs/ the jobs fail without a message
cd <slurm folder> && cp ../he-compartment-prediction/slurm/predict_he.sh .
ls <H&E folder>/*.ndpi > slides.txt                               # one slide per line, <H&E folder> with its full path
```

Then the weights. Accept the [CytoFormer terms](#weights) first. Run this line alone, paste the Hugging Face token and press Enter. It is not shown:

```bash
read -rs T && export SINGULARITYENV_HF_TOKEN=$T
```

```bash
singularity exec --cleanenv --no-home --pwd /code \
    --bind "$PWD/../he-compartment-prediction/pipeline:/code:ro" --bind "$PWD/../he-compartment-prediction/weights:/weights" \
    docker://ghcr.io/lukashats/he-compartment-prediction:0.1.0-rc1-cuda python check_setup.py --weights /weights --download
unset T SINGULARITYENV_HF_TOKEN    # or sbatch hands the token to every job
```

This first command with the image also loads it (3.9 GB) into the Singularity cache, where the jobs find it.

**Run**, from the slurm folder:

```bash
sbatch --array=<line> predict_he.sh                       # first only one slide, cat -n slides.txt shows the lines
sbatch --array=1-$(wc -l < slides.txt)%4 predict_he.sh    # when it is finished: all, 4 at the same time
```

**Look:**

```bash
squeue --me
ls ../he_predictions/*_summary.json | wc -l                          # finished slides
sacct -j <job id> --format=JobID%20,State,ExitCode,Elapsed,MaxRSS    # time and memory, also of failed jobs
```

- **Something failed or ran out of time:** when no job is left, run the same command again. Finished slides are skipped, and a finished IGNITE map is used again. The nuclei start again from zero, so a job that ran out of time needs more of it: `sbatch --time=24:00:00 --array=...`.
- **Options** of `predict_he.py` go to the end, for example `--tumour-cut 0.0006`. Then finished slides are not skipped.
- **While jobs run or wait**, do not change `slides.txt` or the clone, and do not send the same slides a second time. Every job reads them when it starts.
- Every slide needs its own file name, because the results are named after it.

### Building the images

The recipe is in `container/`. The CPU image takes about 5 minutes. To run your own image, put its name into the commands above. A CPU image built on a Mac with an ARM chip runs there without `--platform`.

```bash
docker build --build-arg TORCH=cpu -t he-compartment-prediction:0.1.0-dev-cpu container      # 1.7 GB, on a Mac with an ARM chip 1.5 GB
docker build --build-arg TORCH=cu126 -t he-compartment-prediction:0.1.0-dev-cuda container   # 7.3 GB, CUDA 12.6, only linux/amd64
python container/check_image.py he-compartment-prediction:0.1.0-dev-cpu                      # packages, versions, nothing of ours inside
```

On a Mac with an ARM chip, add `--platform linux/amd64` to the `docker build` of the CUDA image. All packages are pinned in the lists in `container/`. If `pipeline/requirements.txt` changes, they have to be made again.

**On GitHub**, a workflow builds and checks both images. It is started by hand: Actions > Container > Run workflow. The images are only published if "publish" is ticked and every check of both passes. An existing version is never overwritten, so each publish needs a new version number, also if only one of the two uploads worked.

## Moving the regions to the mIF

In the VALIS environment, with the registration that VALIS saved:

```bash
python pipeline/geojson_to_mif.py predictions/<slide>.geojson --registrar <file>.pickle --sample <imageid> --out on_mif
```

**The mIF has to be the reference image of the registration.** With the H&E as reference the script stops with an error.

| Option | Meaning |
|---|---|
| `--out <folder>` | where the results go, required |
| `--registrar <file>` | registrar pickle of a VALIS run with one H&E and one mIF image. Needs `--sample` |
| `--registration <folder>` | instead of `--registrar`: the folder of a sample from our script `run_valis.py --variants`. `best_run.json` in it names the right registration |
| `--sample <name>` | name of the output, the `imageid` of the mIF cells. Default with `--registration`: the name of the folder |
| `--crop <file>` | with `--registrar`, if only a part of the H&E was registered: JSON with `x0`, `y0`, `w`, `h`, `mirrored` |

**Output**
- `<sample>.geojson`: the regions in mIF pixels. Opens in QuPath.
- `<sample>_transfer.json`: the registration that was used and the number of regions, or the reason why there are none.

Without a usable registration, or with fewer than 20 matches, it ends with exit code 3 and writes only the reason. With `--registration` it stops with an error if another H&E was registered.

**Tested on biopsy A:** 458 of 459 regions moved in 12 s, 4 repaired. **Cropped and mirrored H&E**, made from one real pair: 200 known points each landed a median of 4.7 µm (cropped) and 6.1 µm (mirrored) from where they should be. An H&E that is mirrored and also cropped at the left or top was not tested.

## `carcinoma` is not the hand-drawn `tumor`

- The hand-drawn `tumor` and `adjacent_healthy` of the mIF analysis are **regions of interest**: they say which part of the section is analysed, with everything in it.
- Our `carcinoma` is a **tissue class**: only the tumour nests.

**Never merge the two names, and never rename one into the other.** Do not add `carcinoma` to lists that contain `tumor`. The name of this repository says "compartment", but the regions do not replace the hand-drawn compartments. The predicted classes also cannot tell stroma next to the tumour from stroma in a large healthy piece of tissue.

## Important: the tumour cut-off

CytoFormer as released misses about two thirds of the tumour nuclei on our slides, because it nearly always prefers `Epithelium`. We therefore call epithelium tumour as soon as `p_tumor / (p_tumor + p_Epithelium)` is above **0.0012**. Counted on single nuclei, each with its own score:

| | Tumour nuclei found | Healthy nuclei called tumour |
|---|---|---|
| As released | 35% | 0% |
| With the cut-off | 92% | 7% |

- **One value for the whole cohort.** Tuned per slide, patients can no longer be compared.
- **Another cohort, scanner or stain: check it first.** This needs [he_toolbox](https://github.com/LukasHats/he_toolbox): annotate some tumour and healthy epithelium on several slides, run its approaches 4 and 5 on them, and choose the value like `best_cut` in [compare.py](https://github.com/LukasHats/he_toolbox/blob/main/common/compare.py) does. The whole script also reads the results of approaches 1, 2 and 7.
- On our slides, half or double the value changes the result by only about 2 points.
- The value is printed at the start of every run and saved in `<slide>_summary.json`.

**A higher value is the dangerous direction:** it calls more tumour healthy. A lower value costs healthy epithelium. Here a nucleus counts by the finished region it lies in, so the numbers differ from the table above. Mean of 31 slides:

| Cut-off | Tumour in a healthy region | Healthy epithelium found | Healthy called tumour |
|---|---|---|---|
| **0.0012 (default)** | **7.8%** | **94.9%** | **3.9%** |
| 0.0006 | 5.9% | 93.6% | 5.1% |
| 0.0002 | 3.0% | 90.8% | 7.9% |

The loss with a lower cut-off sits on few slides, but there it is large: with 0.0002, three slides lose 28 to 46 points of healthy epithelium.

## How good is it?

Every nucleus was scored in 71 spots of 0.4–0.8 mm on annotated areas. A nucleus is right if it lies inside a region with the right name. Tumour and healthy epithelium: epithelial nuclei, mean over 31 slides. Alveolar and necrosis: area, 8 slides each.

| | Tumour | Healthy epithelium | Healthy called tumour | Alveolar | Necrosis |
|---|---|---|---|---|---|
| **Default** | 87% | 95% | 4% | 82% | 85% |
| **Default, section shifted by 20 µm** | 86% | 93% | 4% | | |
| `--fast` | 86% | 83% | 4% | 89% | 85% |
| IGNITE alone | 91% | 39% | 42% | 79% | 84% |

Three whole biopsies, share of the annotated area with the right name. No healthy tissue was called tumour. Times on a Mac, with other jobs running:

| | Tissue | Nuclei | Time | Tumour | Healthy epithelium | Alveolar | Necrosis |
|---|---|---|---|---|---|---|---|
| Biopsy A | 7.5 mm² | 33,000 | 71 min | 96% | not annotated | 67% | 88% |
| Biopsy B | 9.6 mm² | 28,000 | 72 min | 90% | 85% | 97% | not annotated |
| Biopsy C | 18.3 mm² | 122,000 | 4 h | 80% | 99% | not annotated | 70% |

**Against the real panCK stain** (biopsy A, neighbouring section): 82% of the predicted tumour area is clearly panCK+, 49% of the healthy epithelium, 22% of the alveolar tissue, 15% of the stroma and 7% of the blood.

## Limits

- **The dangerous error is tumour called healthy.** It happens for example where many inflammatory or dying cells lie between the tumour cells. 7.8% of the tumour nuclei lie in a healthy region (mean of 31 slides), about 90% of it on 5 slides. On biopsy C, 8% of the annotated tumour area is called healthy, nearly all in one of nine outlines.
- **The errors sit on few slides.** On 3 of 31 slides less than half of the tumour nuclei are right: the tumour is taken for macrophages (2 slides) or for healthy epithelium (1 slide). No setting that we tested repairs this.
- **Necrosis:** one of the 8 slides is missed completely. Some fibrin is called necrosis, and loose cells next to the tissue often are.
- **The epithelium regions are 10 µm broader on purpose.** 10% instead of 1% of the nuclei in annotated stroma lie inside one. This matters if immune cells are compared between tumour and stroma.
- **The cut-off and the settings were chosen on the same slides** that the numbers come from.
- **Not tested:** CUDA, SLURM, and a whole slide from start to finish with this version of the code. On the Mac, the regions of biopsies A, B and C were drawn again from saved nuclei, and a small box was predicted in full. Both gave the same result as before. Linux was only tested with a small box, in the [container](#container) on the Mac.

## Where the evidence is

The full evidence, all tests of the settings and the code that compares the models are in [he_toolbox](https://github.com/LukasHats/he_toolbox). Comments in the code that name `common/compare.py`, `pipeline/README.md` or "the README" mean the files there.

## Licence

The licence of our own code is not decided yet, so there is no LICENSE file. The weights have their own licences, see [above](#weights).
