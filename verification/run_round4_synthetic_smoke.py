"""Persistent synthetic engineering fixture. No real-speech performance claim."""
from pathlib import Path
import sys
import time
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.cross_actor_round4.test_round4 import fixture
from experiments.cross_actor_round4.run import execute,package
from experiments.cross_actor_round4.reporting import summarize
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
args,p=fixture(ROOT/'verification/round4_synthetic_smoke')
assert execute(args,p,time.monotonic()+120)
print(summarize(args.out))
assert execute(args,p,time.monotonic()+120)
print('Completed runs skipped; outer predictions retained.')
package(Path(args.out))
