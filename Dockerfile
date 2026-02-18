FROM pytorch/pytorch:2.4.0-cuda12.4.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

WORKDIR /workspace

COPY requirements.txt /workspace/requirements.txt
RUN pip install --upgrade pip && pip install -r /workspace/requirements.txt

COPY train_probe.py /workspace/train_probe.py
COPY infer_probe.py /workspace/infer_probe.py
COPY probe_components.py /workspace/probe_components.py
COPY configs /workspace/configs
COPY scripts /workspace/scripts

CMD ["python", "train_probe.py", "--config", "configs/probe.yaml"]
