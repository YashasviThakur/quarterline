#!/bin/sh
# HydraDB (local-folder store) and the app in one container.
#   node.sh build   build the graph from the cached extraction, then stop the database cleanly
#   node.sh serve   start the database, then the app
set -e
STORE=/app/store
TOKEN=$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')
mkdir -p "$STORE" /tmp/hydra/cache
printf '%s\n' "$TOKEN" > /tmp/hydra/auth-token

env CLOUD_PROVIDER=local LOCAL_PATH="$STORE" \
    GRAPH_NAMESPACE=default GRAPH_ID=default GRAPH_CELL_ID=cell-0 GRAPH_CELLS=cell-0 GRAPH_NODE_ID=node-0 \
    GRAPH_BOLT_NODE_ADDRESSES=node-0=127.0.0.1:7687 GRAPH_ADVERTISED_BOLT_ADDR=127.0.0.1:7687 \
    GRAPH_DATA_CACHE_DIR=/tmp/hydra/cache GRAPH_AUTH_TOKEN_FILE=/tmp/hydra/auth-token \
    GRAPH_ALLOW_PLAINTEXT=true GRAPH_USAGE_REPORT_ENABLED=false RUST_LOG=error \
    graph-node &
NODE=$!
export HYDRADB_URI=bolt://127.0.0.1:7687 HYDRADB_TOKEN="$TOKEN"
until /opt/venv/bin/python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:9090/readyz', timeout=2)" 2>/dev/null; do
    kill -0 $NODE
    sleep 1
done

if [ "$1" = build ]; then
    /opt/venv/bin/python -m quarterline.build --split new
    kill -TERM $NODE
    wait $NODE || true
else
    exec /opt/venv/bin/python run.py
fi
