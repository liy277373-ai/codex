"""Check author's T3 energy and its gradient against assembled FEM before training."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'upstream'))
from data.elasticity.data_generate import assemble_K_T3, add_traction_on_edges, apply_dirichlet
from practical_problems.Elasticty_holes.geo.exp_elas_PINO_transolver import total_potential_energy_T3, elasticity_matrix

data = np.load(ROOT/'data/plate_small.npz', allow_pickle=True)
index = 32
xy = data['coord'][index].astype(np.float64)
tri = data['tri'][index].astype(np.int64)
edges = data['right_edges'][index].astype(np.int64)
fixed = data['left_nodes'][index].astype(np.int64)
K = assemble_K_T3(xy, tri, E=100., nu=.25, plane_stress=True)
force = add_traction_on_edges(np.zeros(2*len(xy)), xy, edges, traction=(1., 0.))
K, force = apply_dirichlet(K, force, np.sort(np.r_[2*fixed, 2*fixed+1]))

class FixedField(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.raw = torch.nn.Parameter(torch.tensor(np.random.default_rng(2026).normal(scale=.01, size=xy.shape)))
    def forward(self, points, features):
        return self.raw.unsqueeze(0)

field = FixedField()
energy, _, _, displacement = total_potential_energy_T3(
    torch.tensor(xy), torch.tensor(tri), torch.tensor(edges), torch.tensor(fixed),
    field, elasticity_matrix(100., .25, dtype=torch.float64), dtype=torch.float64)
u = displacement.detach().numpy().ravel()
matrix_energy = .5*u@(K@u)-force@u
energy.backward()
expected_gradient = (K@u-force).reshape(-1, 2)*(xy[:, 0]/5.)[:, None]
energy_error = abs(energy.item()-matrix_energy)
gradient_error = float(np.max(np.abs(field.raw.grad.numpy()-expected_gradient)))
assert np.isclose(energy.item(), matrix_energy, atol=1e-10, rtol=1e-10)
assert gradient_error < 1e-10
reference = data['disp2D'][index].astype(np.float64).ravel()
reference_residual = float(np.linalg.norm(K@reference-force)/np.linalg.norm(force))
assert reference_residual < 1e-9
result = {'geometry_seed': index, 'energy_absolute_difference': energy_error,
          'gradient_max_absolute_difference': gradient_error,
          'reference_relative_residual_l2': reference_residual,
          'constitutive_model': 'plane_stress', 'passed': True}
(ROOT/'results/physics_check.json').write_text(json.dumps(result, indent=2), encoding='utf8')
print(json.dumps(result, indent=2))
