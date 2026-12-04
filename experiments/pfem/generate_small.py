"""Generate a small geometry-only plate dataset with the pinned author's FEM code."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'upstream'))
from data.elasticity.data_generate import solve_plate_with_hole

parser = argparse.ArgumentParser()
parser.add_argument('--ntrain', type=int, default=32)
parser.add_argument('--ntest', type=int, default=8)
parser.add_argument('--grid', type=int, default=40)
args = parser.parse_args()
assert args.ntrain > 0 and args.ntest > 0 and args.grid >= 20
destination = ROOT / 'data'
destination.mkdir(exist_ok=True)
results = ROOT / 'results'
results.mkdir(exist_ok=True)
fields = {key: [] for key in ['coord', 'tri', 'disp2D', 'right_edges', 'left_nodes']}
start = time.perf_counter()
for seed in range(args.ntrain + args.ntest):
    xy, tri, uv, edges, fixed = solve_plate_with_hole(
        Nx=args.grid, Ny=args.grid, hole_type='grf_blob',
        grf_alpha=10.0, grf_tau=7.0, grf_seed=seed, hole_frac=0.12,
        alpha_factor=2.5, E=100.0, nu=0.25, force_right=1.0, plot=False)
    assert np.isfinite(uv).all(), f'Nonfinite reference at seed {seed}'
    assert tri.min() >= 0 and tri.max() < len(xy)
    assert np.max(np.abs(uv[fixed])) < 1e-12
    for key, value in zip(fields, [xy, tri.astype(np.int32), uv, edges.astype(np.int32), fixed.astype(np.int32)]):
        fields[key].append(value)
    print(f'{seed+1}/{args.ntrain+args.ntest}: nodes={len(xy)}, elements={len(tri)}', flush=True)
arrays = {}
for key, values in fields.items():
    array = np.empty(len(values), dtype=object)
    array[:] = values
    arrays[key] = array
path = destination / 'plate_small.npz'
np.savez(path, **arrays)
config = {'upstream_url': 'https://github.com/yizheng-wang/PFEM',
          'upstream_commit': subprocess.check_output(['git', '-C', str(ROOT/'upstream'), 'rev-parse', 'HEAD'], text=True).strip(),
          'benchmark': 'elastic_plate_geometry_only', 'grid': [args.grid, args.grid],
          'ntrain': args.ntrain, 'ntest': args.ntest,
          'train_geometry_seeds': list(range(args.ntrain)),
          'test_geometry_seeds': list(range(args.ntrain, args.ntrain+args.ntest)),
          'E': 100.0, 'nu': 0.25, 'mode': 'plane_stress', 'traction': [1.0, 0.0],
          'grf_alpha': 10.0, 'grf_tau': 7.0,
          'nodes': [len(x) for x in fields['coord']],
          'elements': [len(x) for x in fields['tri']],
          'generation_seconds': time.perf_counter()-start,
          'dataset_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
          'training_plan': {'epochs': 500, 'seed': 2026, 'layers': 3, 'hidden': 128,
                            'heads': 8, 'tokens': 64, 'learning_rate': 0.002,
                            'batch_size': 1, 'save_every': 25},
          'comparison_plan': {'held_out_only': True, 'solver': 'authors_fem_solve_cg',
                              'absolute_tolerances': [1e-3, 1e-6],
                              'scipy_default_relative_tolerance': 1e-5,
                              'maxiter': 10000, 'timing_repeats': 3}}
(results/'config.json').write_text(json.dumps(config, indent=2), encoding='utf8')
print(f'Saved {path}; {config["generation_seconds"]:.2f} seconds', flush=True)
