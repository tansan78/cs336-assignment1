#!/bin/bash

# 1. Ensure the local directory exists
mkdir -p data/

# 2. Download all contents from the remote "data" folder in the "tb_logs" volume 
# to the local "data/remote_logs/" directory.
uv run modal volume get  --force basics-santan output data/ && \
uv run modal volume rm -r basics-santan output && \
echo "Done! Logs downloaded and removed from remote volume."