"""The weights of the three models: where they come from, where they lie, and their checksums.

With --weights <folder>:
  <folder>/cytoformer/checkpoint.pth
  <folder>/nulite/NuLite_H_exported.pt2
  <folder>/ignite/models/he/nnUNet.../fold_<0-4>/model_best.model
Without it: CytoFormer and NuLite in the Hugging Face cache, IGNITE in data/ignite.
"""

from pathlib import Path

# repository, file and version on Hugging Face
HUB = {"cytoformer": ("zhihuanglab/CytoFormer", "checkpoint.pth", "6a3572026e491774e7530beb3485e31459fdbee5"),
       "nulite": ("RendeiroLab/LazySlide-models", "NuLite/NuLite_H_exported.pt2", "4d4b7bb3195870d2869fd9d9bd77c65235145819")}
IGNITE_ZIP, IGNITE_MD5 = "https://zenodo.org/records/15674785/files/models.zip?download=1", "31a34306d6045d5ca80becb90b5d51b5"
IGNITE = "ignite/models/he/nnUNetTrainerV2_BN_pathology_DA_ignore0_hed005__nnUNet_RGB_scaleTo_0_1_bs8_ps512"

# sha256 of every file in the folder, those of IGNITE from the models.zip with the md5 above
FILES = {
    "cytoformer/checkpoint.pth": "e93362f4e894cad5d02cf72d944702f7fd9b95b5fc25eedf01406adf1c7b7ead",
    "nulite/NuLite_H_exported.pt2": "43d6c8288778345febbbea81f68902746415e1845eedd1a2d706cd545c77942b",
    f"{IGNITE}/fold_0/model_best.model": "d784fee592d9f233b712a8ea5f7ffde1873643bc1279c4c3754b7032f36114a5",
    f"{IGNITE}/fold_1/model_best.model": "89295be27511cae89710f22c335b2db00d3e8249f557d4dea00fa69d2f173d9e",
    f"{IGNITE}/fold_2/model_best.model": "cf4544f1e68bb80fa934231fdd0880b5e8d3af9669bee15a3f998d2bb99efaec",
    f"{IGNITE}/fold_3/model_best.model": "283c12fe8fb89997fc19a646700c44d1cf63ff051f81280378cdd532b63a3065",
    f"{IGNITE}/fold_4/model_best.model": "3bcda590be970630934ef40988cd520b16cd039251802791cbee96d8eb2e4eee",
}


def missing(folder):
    return [file for file in FILES if not (folder / file).is_file()]


def hub_file(name, folder=None):
    """Path of the weights of CytoFormer or NuLite: in the weights folder, or in the Hugging Face cache (downloaded if they are not there)."""
    repo, file, revision = HUB[name]
    if folder:
        return folder / name / Path(file).name
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, file, revision=revision)
