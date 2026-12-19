FROM apache/airflow:3.1.3-python3.12

COPY --from=ghcr.io/astral-sh/uv:latest \
    /uv /usr/local/bin/uv

ENV UV_PYTHON_INSTALL_DIR=/home/airflow/.local/share/uv/python

COPY --chown=airflow:root \
    airflow/requirements.txt /tmp/ml-requirements.txt

RUN uv python install 3.14 \
    && uv venv --python 3.14 /home/airflow/ml-venv \
    && uv pip install \
        --python /home/airflow/ml-venv/bin/python \
        -r /tmp/ml-requirements.txt

ENV ML_PYTHON=/home/airflow/ml-venv/bin/python
ENV PYTHONPATH=/opt/project

