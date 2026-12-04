"""Create an isolated tiny parent suite for testing the actual round-five CLI."""
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.cross_actor_round4.test_round4 import fixture
from experiments.cross_actor_round4.run import execute
from experiments.cross_actor_round4.data import atomic_json
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
args,p=fixture(ROOT/'verification/round5_cli_synthetic_source')
p['torch_version']=str(torch.__version__);atomic_json(Path(args.out)/'protocol.json',p)
assert execute(args,p,float('inf'))
print('Created synthetic engineering parent only: '+args.out)
