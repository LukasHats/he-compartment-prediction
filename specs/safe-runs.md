# Spec: no lost results, no silent errors

Status: APPROVED by the user on 2026-12-30, without the part on `geojson_to_mif.py`, which goes to the VALIS session (see "Not here"). **Done on 2026-12-30, see "Result"; not yet accepted by the user.** It comes after stage 1b and before stage 2 of `pipeline-container.md`. `TB` is explained in `handover.md`.

## Goal

Two scripts stop early and say clearly what is wrong, instead of losing results or going on with a wrong input. The method does not change.

## What must be true

**A. `check_setup.py --download`** (the three points planned since stage 1), with and without `--weights`

1. **The first download that fails ends the run**, with exit code 1. CytoFormer comes first, so without access nothing else is downloaded. The message still names the model page. If CytoFormer is already there, no access is needed.
2. **An interrupted download is continued** by the next run, for CytoFormer and IGNITE (2.5 and 2.1 GB): only the missing part is loaded. The checksum decides whether the result is right. If it is wrong, the kept part is deleted and the message says to run it again. Still no unfinished file under its final name.
3. **Without internet** the message says so in one sentence, and the run ends within about two minutes, also if the network does not answer at all (typical for compute nodes behind a firewall). If `HF_HUB_OFFLINE` is set, the message names that variable instead.

**B. `predict_he.py` never deletes results before it is sure that it can replace them**

4. Before anything is deleted or computed, all three models are there, also without `--weights`. In that case CytoFormer and NuLite may still be downloaded into the Hugging Face cache, as now, but before IGNITE runs. If a model is missing, the script stops with a message that names the command to get it.
5. If the output folder holds results of this slide with another `--crop` or `--fast` setting, the script stops and changes nothing. The message names both ways out: another `--out`, or `--redo`. With `--redo` everything is computed again, as now. The same holds if any result of the slide is there without the IGNITE map, because then its setting is not known (added after the review).

**README:** the sentences about these points are corrected, because the script now stops instead of going on without a warning.

## What must stay the same

- The method: same regions, classes, numbers and file formats. No threshold, default or option changes.
- A second run with the same settings, or with a new `--tumour-cut`, still only draws the regions again, without weights.
- `check_setup.py` without `--download` only looks, and reports every problem, not only the first.
- The token is never an option, never printed and never saved by our code.
- `he_toolbox`, its `outputs/`, the slides and the conda environments are only read. `geojson_to_mif.py` is not changed. Docker is not needed and not touched.

## Files that may change

`pipeline/check_setup.py`, `pipeline/predict_he.py`, `README.md`; `pipeline/weights.py` only if two scripts need the same function. Results go to `outputs/safe-runs/`.

## Checks

"Unchanged" means: same checksums of all files in the folder before and after.

| # | Check | Expected |
|---|---|---|
| 1 | `check_setup.py --weights <empty folder> --download` with an empty `HF_HOME` and no token, and once with a wrong token | exit code 1, the model page is named, no NuLite or IGNITE file and no download of them started |
| 2 | The same without a token, but with CytoFormer already in the folder | NuLite and IGNITE are downloaded, exit code 0 |
| 3 | IGNITE and CytoFormer each stopped after about 0.5 GB, then run again | the second run loads only the rest, shown in bytes; all checksums right, exit code 0 |
| 4 | **With a small file from a local test server**, not the real ones, for both ways of downloading (CytoFormer and IGNITE): one byte of the kept part changed, then run again, then once more | first a message about the wrong checksum and exit code 1, the kept part is gone, then a complete download |
| 5 | Without internet (blocked), with a network that does not answer, and with `HF_HUB_OFFLINE=1` | one clear message each, exit code 1, less than about two minutes |
| 6 | Finished results of A: `--redo` without `--weights`, once with IGNITE missing and once with CytoFormer missing | stops, results unchanged |
| 7 | Finished results of the box of B: run without `--crop`, and with `--fast`, into the same folder; then `--fast` with `--redo` | the first two stop and leave the results unchanged; the third computes again |
| 8 | **Same results as before:** R2 (regions of A, B and C drawn again) and R2b (box of B in full) of `pipeline-container.md` | 459, 1,534 and 945 regions; 567 nuclei and 29 regions; all equal |
| 9 | Search for sample names, local paths, tokens and personal details in everything git tracks | nothing found |

Effort: one executor, one reviewer. The orchestrator repeats only checks 8 and 9. The real files are downloaded once, by the executor for checks 2 and 3. The reviewer uses small local files and the executor's logs.

Check 4 was shortened on 2026-12-30, because the real files load with only about 1 MB/s: before, it asked for one more complete download. The report says that a damaged download was tested with a small file only.

## Decision of the user (2026-12-30)

With another `--crop` or `--fast` in the same folder the script stops, it does not only warn. The saved results can be hours of work.

## Known facts and assumptions

- Zenodo can continue a download (tested on 2026-12-30: it sends exactly the bytes that were asked for).
- The Hugging Face library can continue one too, but as far as its code shows not with its faster transfer `hf_xet`, which is installed. The executor finds out with check 3. If continuing only works without `hf_xet`, it is switched off for this download, and the executor reports the difference in speed.
- Check 3 needs the access to CytoFormer that this Mac has, and downloads about 8 GB in total.

## Result (2026-12-30)

All checks passed. The first review found two gaps in `predict_he.py`: `--redo` deleted the nuclei before IGNITE had run, and results without an IGNITE map were overwritten. Both are fixed, and the second review was clean. The orchestrator repeated checks 8 and 9 on the final code. Checks 1 to 7 ran before these fixes and were not repeated as a whole; the fixed cases have their own tests. Evidence: `outputs/safe-runs/REPORT.md`.

Known limits:

- Continuing CytoFormer and NuLite only works without `hf_xet`, so `check_setup.py` switches it off: about 5 instead of 17 MB/s.
- If Zenodo does not answer within 10 seconds per address, the run ends and has to be started again. What is loaded is kept.
- With `--redo`, a damaged CytoFormer or NuLite file is only noticed after IGNITE, when the old nuclei are gone. `check_setup.py` finds damaged files in a `--weights` folder before. The old nuclei are also lost if the disk is full when the new IGNITE map is saved.
- Not tested: the damaged download with the real IGNITE and CytoFormer files, a real firewall, CUDA, SLURM, Linux, a whole slide from start to finish.

## Not here

- **`geojson_to_mif.py`** (user, 2026-12-30). The transfer runs in the VALIS container, as its own step after registration and prediction. The script moves next to `run_valis.py` when that is ported to `tspc`. Until then it stays here unchanged, afterwards it is removed here. The check that the mIF is the reference image goes to the VALIS session as a requirement.
- The comments in the code that name files of `he_toolbox`. The README explains them.
- The 10 µm growth over blood: part of the method, stays as it is.
- Everything of stage 2.
