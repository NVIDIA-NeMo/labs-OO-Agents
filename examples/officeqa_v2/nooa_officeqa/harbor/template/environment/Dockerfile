# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM python:3.12.11-slim-bookworm@sha256:519591d6871b7bc437060736b9f7456b8731f1499a57e22e6c285135ae657bf7

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.11.32

# Exactly the dependencies of the example's uv.lock, exported when the task was written. The
# example's package is not installed: Harbor's configuration mounts it.
COPY requirements.txt /opt/officeqa-requirements.txt
RUN uv venv /opt/officeqa-venv \
    && uv pip sync --python /opt/officeqa-venv/bin/python \
       --no-cache /opt/officeqa-requirements.txt

# NeMo Retriever checks each query with the embedding model's tokenizer, which it would otherwise
# download from Hugging Face in every trial, without a token, as the containers get none.
ENV HF_HOME=/opt/huggingface
COPY embedding.json /opt/officeqa-embedding.json
RUN /opt/officeqa-venv/bin/python -c "import json; \
from nemo_retriever.models.inference.embedding_input import configure_embedding_input_policy; \
settings = json.load(open('/opt/officeqa-embedding.json')); \
configure_embedding_input_policy({**settings, 'input_type': 'query'})" \
    && chmod -R a+rwX /opt/huggingface

RUN mkdir -p /workspace /logs/agent /logs/verifier \
    && chmod 0777 /workspace /logs/agent /logs/verifier
