
from scripts.modal_utils import *


WORLD_SIZE = 4


@app.function(
    image=build_image(),
    gpu=f"A100-80GB:{WORLD_SIZE}",          # Allocates an 8x A100 (80GB) node
    volumes=VOLUME_MOUNTS,
    timeout=60 * 60 * 1,        # Max run time (e.g., 1 hours)
)
def train():
    import torch.multiprocessing as mp

    from cs336_basics.train import start_process
    
    mp.spawn(fn=start_process, args=(WORLD_SIZE, ), nprocs=WORLD_SIZE, join=True)