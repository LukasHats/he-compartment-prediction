# The packages for pipeline/, without our code and without weights: both are mounted. How to build and run it: README.md, "Container"
FROM python:3.11-slim-trixie@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

# cpu or cu126: which torch-<TORCH>.txt is installed
ARG TORCH=cpu

# Apptainer mounts the user's home folder: packages in ~/.local must not replace the pinned ones, and all caches go to /tmp.
# torch asks for a user name. Without USER it stops with an error if the image does not know the user id.
ENV PYTHONNOUSERSITE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    XDG_CACHE_HOME=/tmp/.cache \
    HF_HOME=/tmp/.cache/huggingface \
    TORCH_HOME=/tmp/.cache/torch \
    MPLCONFIGDIR=/tmp/.cache/matplotlib \
    NUMBA_CACHE_DIR=/tmp/.cache/numba \
    USER=user

# ps, for Nextflow
RUN apt-get update && apt-get install -y --no-install-recommends procps && rm -rf /var/lib/apt/lists/* /var/cache/apt /var/log/*

# Only finished packages, so no compiler is needed. The lists are complete: with --no-deps pip adds nothing, pip check finds what is missing.
RUN --mount=type=bind,target=/lists pip install --no-cache-dir --no-deps --only-binary=:all: \
        -r /lists/requirements.txt -r /lists/torch-${TORCH}.txt \
    && pip check

LABEL org.opencontainers.image.title="he-compartment-prediction" \
      org.opencontainers.image.description="Python packages for the H&E tissue regions (NSCLC). Without the code and the weights" \
      org.opencontainers.image.source="https://github.com/LukasHats/he-compartment-prediction" \
      he-compartment-prediction=""

# No entrypoint: the image runs the command that it is given.
ENTRYPOINT []
CMD ["bash"]
