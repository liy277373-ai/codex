"""Run the author's unmodified training entry point with the recorded small configuration."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import time
import torch

ROOT = Path(__file__).resolve().parent
config = json.loads((ROOT/'results/config.json').read_text(encoding='utf8'))
plan = config['training_plan']
assert torch.cuda.is_available(), 'The recorded run requires CUDA.'
torch.set_num_threads(4)
x = torch.randn(32, 32, device='cuda', requires_grad=True)
(x @ x.T).sum().backward()
assert torch.isfinite(x.grad).all()
device = {'torch': torch.__version__, 'cuda': torch.version.cuda,
          'gpu': torch.cuda.get_device_name(), 'capability': torch.cuda.get_device_capability(),
          'gpu_memory_bytes': torch.cuda.get_device_properties(0).total_memory}
run = ROOT/'runs/plate_small'
run.mkdir(parents=True, exist_ok=True)
command = [sys.executable, '-u', '-m', 'practical_problems.Elasticty_holes.geo.exp_elas_PINO_transolver',
           '--path', str(ROOT/'data/plate_small.npz'), '--out_dir', str(run),
           '--ntrain', str(config['ntrain']), '--ntest', str(config['ntest']),
           '--epochs', str(plan['epochs']), '--seed', str(plan['seed']),
           '--n_layers', str(plan['layers']), '--n_hidden', str(plan['hidden']),
           '--n_heads', str(plan['heads']), '--slice_num', str(plan['tokens']),
           '--lr', str(plan['learning_rate']), '--batch_size', str(plan['batch_size']),
           '--save_every', str(plan['save_every'])]
env = dict(os.environ, MPLBACKEND='Agg', PYTHONIOENCODING='utf-8',
           OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
start = time.perf_counter()
with (ROOT/'results/training.log').open('w', encoding='utf8') as log:
    subprocess.run(command, cwd=ROOT/'upstream', env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
elapsed = time.perf_counter()-start
text = (ROOT/'results/training.log').read_text(encoding='utf8')
assert 'skipped=' not in text, 'The author training loop skipped nonfinite samples.'
history = json.loads((run/'metrics_history.json').read_text())
assert history[-1]['epoch'] == plan['epochs']
shutil.copy2(run/'model.pt', ROOT/'results/model.pt')
shutil.copy2(run/'metrics_history.json', ROOT/'results/training_metrics.json')
record = {'device': device, 'training_seconds_including_plots': elapsed,
          'command': command, 'final_metrics': history[-1], 'nonfinite_samples_skipped': 0}
(ROOT/'results/training_run.json').write_text(json.dumps(record, indent=2), encoding='utf8')
print(json.dumps(record, indent=2), flush=True)
