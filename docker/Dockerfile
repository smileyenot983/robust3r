FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

LABEL org.opencontainers.image.title="Robust3R" \
      org.opencontainers.image.licenses="CC-BY-NC-SA-4.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/opt/robust3r:/opt/robust3r/src \
    XDG_CACHE_HOME=/tmp/cache \
    HF_HOME=/tmp/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/robust3r
COPY requirements.txt ./requirements.txt
RUN python -m pip install -r requirements.txt

# Optional Gaussian-rendered training logs; ordinary training does not need gsplat.
ARG INSTALL_GSPLAT=false
ARG TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0+PTX"
ARG MAX_JOBS=2
RUN if [ "$INSTALL_GSPLAT" = "true" ]; then \
        python -m pip install gsplat==1.5.3; \
    fi

COPY . ./
RUN cd src/croco/models/curope && python setup.py build_ext --inplace
RUN chmod -R a+rX /opt/robust3r

CMD ["bash"]
