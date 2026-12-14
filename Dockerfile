# One container: HydraDB 0.5.0 and Quarterline. The graph is built while the image is built, from the committed
# extraction cache, so starting needs no model and takes seconds.
#
#   docker build -t quarterline . && docker run --rm -p 7860:7860 quarterline
FROM ghcr.io/hydra-db/hydradb:0.5.0
USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt ./
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt
COPY quarterline ./quarterline
COPY benchmark ./benchmark
COPY deploy ./deploy
COPY run.py ./
COPY cache/llm.sqlite ./cache/llm.sqlite
RUN /opt/venv/bin/python benchmark/get_data.py && sh deploy/node.sh build && rm -rf /tmp/hydra && chown -R 10001 /app
ENV PYTHONUNBUFFERED=1 PORT=7860 HOST=0.0.0.0 QL_EMBED_MODEL=off QL_SPLIT=new
EXPOSE 7860
USER 10001
# the base image's entrypoint starts the database alone, so replace it
ENTRYPOINT ["sh", "deploy/node.sh", "serve"]
CMD []
