"""Compare author CG solves on held-out geometries, without changing the model or FEM code."""
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'upstream'))
from model.Transolver_Irregular_Mesh import Model
from data.elasticity.data_generate import assemble_K_T3, add_traction_on_edges, apply_dirichlet
from practical_problems.Elasticty_holes.geo.computation_time_finetune import fem_solve, transolver_predict
from practical_problems.Elasticty_holes.geo.exp_elas_PINO_transolver import total_potential_energy_T3, elasticity_matrix

torch.set_num_threads(4)
config = json.loads((ROOT/'results/config.json').read_text(encoding='utf8'))
plan = config['training_plan']
device = torch.device('cuda')
model = Model(space_dim=2, n_layers=plan['layers'], n_hidden=plan['hidden'], n_head=plan['heads'],
              mlp_ratio=1, fun_dim=0, out_dim=2, slice_num=plan['tokens'], ref=8, unified_pos=0).to(device)
model.load_state_dict(torch.load(ROOT/'results/model.pt', map_location=device, weights_only=True), strict=True)
model.eval()
data = np.load(ROOT/'data/plate_small.npz', allow_pickle=True)
assert set(config['train_geometry_seeds']).isdisjoint(config['test_geometry_seeds'])
rows = []
display = None
relative = lambda a, b: float(np.linalg.norm(a-b)/np.linalg.norm(b))
for index in range(config['ntrain'], config['ntrain']+config['ntest']):
    xy = data['coord'][index].astype(np.float64)
    tri = data['tri'][index].astype(np.int64)
    ref = data['disp2D'][index].astype(np.float64)
    edges = data['right_edges'][index].astype(np.int64)
    fixed = data['left_nodes'][index].astype(np.int64)
    K = assemble_K_T3(xy, tri, E=100., nu=.25, plane_stress=True)
    force = add_traction_on_edges(np.zeros(2*len(xy)), xy, edges, traction=(1., 0.))
    dofs = np.sort(np.r_[2*fixed, 2*fixed+1])
    K, force = apply_dirichlet(K, force, dofs)
    assert np.max(np.abs((K-K.T).data), initial=0) < 1e-10
    assert np.linalg.norm(K@ref.ravel()-force)/np.linalg.norm(force) < 1e-9
    if index == config['ntrain']:
        # Verify that the author's physics loss matches the independently assembled FEM energy.
        raw = torch.tensor(np.random.default_rng(2026).normal(scale=.01, size=xy.shape), dtype=torch.float64)
        class FixedField(torch.nn.Module):
            def forward(self, points, features):
                return raw.unsqueeze(0)
        pi, _, _, uv = total_potential_energy_T3(
            torch.tensor(xy), torch.tensor(tri), torch.tensor(edges), torch.tensor(fixed),
            FixedField(), elasticity_matrix(100., .25, dtype=torch.float64), dtype=torch.float64)
        u = uv.numpy().ravel()
        matrix_energy = .5*u@(K@u)-force@u
        energy_difference = abs(float(pi)-matrix_energy)
        assert np.isclose(float(pi), matrix_energy, rtol=1e-10, atol=1e-10)
    with torch.no_grad():
        transolver_predict(xy, model, device)
    prediction_times = []
    for _ in range(3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        prediction = transolver_predict(xy, model, device)
        torch.cuda.synchronize()
        prediction_times.append(time.perf_counter()-start)
    assert np.isfinite(prediction).all()
    assert np.max(np.abs(prediction[fixed])) == 0
    base = {'geometry_seed': index, 'nodes': len(xy), 'elements': len(tri),
            'pretrain_relative_l2_u': relative(prediction[:, 0], ref[:, 0]),
            'pretrain_relative_l2_v': relative(prediction[:, 1], ref[:, 1]),
            'pretrain_relative_l2_vector': relative(prediction, ref),
            'prediction_seconds_mean': float(np.mean(prediction_times)), 'solves': {}}
    for tol in config['comparison_plan']['absolute_tolerances']:
        solves = {}
        for name, initial in [('zero', None), ('warm', prediction.astype(np.float64).ravel())]:
            elapsed = []
            counts = []
            for _ in range(config['comparison_plan']['timing_repeats']):
                start = time.perf_counter()
                solution, count, residual, trace = fem_solve(
                    xy, tri, edges, fixed, E=100., nu=.25, method='cg',
                    initial_u=None if initial is None else initial.copy(), tol=tol, maxiter=10000)
                elapsed.append(time.perf_counter()-start)
                counts.append(count)
            actual_residual = np.linalg.norm(K@solution.ravel()-force)
            assert actual_residual <= max(tol, 1e-5*np.linalg.norm(force))*1.01
            assert len(set(counts)) == 1
            start_u = np.zeros_like(force) if initial is None else initial
            solves[name] = {'iterations': count, 'relative_l2_vector': relative(solution, ref),
                            'relative_residual_l2': float(actual_residual/np.linalg.norm(force)),
                            'absolute_residual_l2': float(actual_residual),
                            'solve_seconds_including_assembly_mean': float(np.mean(elapsed)),
                            'residual_inf_history': [float(np.max(np.abs(K@start_u-force)))]+[float(z) for z in trace]}
            if index == config['ntrain'] and tol == 1e-3 and name == 'warm':
                display = (xy, tri, ref, prediction, solution)
        base['solves'][str(tol)] = solves
    rows.append(base)
    print(f'held-out seed={index}: prediction L2(u)={base["pretrain_relative_l2_u"]:.5f}', flush=True)

summary = {'test_cases': len(rows), 'model_parameters': sum(p.numel() for p in model.parameters()),
           'pretrain_mean_relative_l2_u': float(np.mean([x['pretrain_relative_l2_u'] for x in rows])),
           'pretrain_std_relative_l2_u': float(np.std([x['pretrain_relative_l2_u'] for x in rows])),
           'pretrain_mean_relative_l2_v': float(np.mean([x['pretrain_relative_l2_v'] for x in rows])),
           'pretrain_mean_relative_l2_vector': float(np.mean([x['pretrain_relative_l2_vector'] for x in rows])),
           'loss_matrix_energy_difference': energy_difference, 'tolerances': {}}
training_record = json.loads((ROOT/'results/training_run.json').read_text(encoding='utf8'))
assert np.isclose(summary['pretrain_mean_relative_l2_u'],
                  training_record['final_metrics']['mean_rel_L2_u'], rtol=1e-4, atol=1e-6)
for tol in config['comparison_plan']['absolute_tolerances']:
    key = str(tol)
    zero = [x['solves'][key]['zero'] for x in rows]
    warm = [x['solves'][key]['warm'] for x in rows]
    mean_zero = float(np.mean([x['iterations'] for x in zero]))
    mean_warm = float(np.mean([x['iterations'] for x in warm]))
    summary['tolerances'][key] = {
        'mean_zero_iterations': mean_zero, 'mean_warm_iterations': mean_warm,
        'ratio_of_mean_iterations': mean_zero/mean_warm,
        'mean_zero_relative_l2_vector': float(np.mean([x['relative_l2_vector'] for x in zero])),
        'mean_warm_relative_l2_vector': float(np.mean([x['relative_l2_vector'] for x in warm])),
        'max_zero_relative_residual_l2': max(x['relative_residual_l2'] for x in zero),
        'max_warm_relative_residual_l2': max(x['relative_residual_l2'] for x in warm),
        'mean_zero_seconds_including_assembly': float(np.mean([x['solve_seconds_including_assembly_mean'] for x in zero])),
        'mean_warm_seconds_including_prediction_and_assembly': float(np.mean([
            x['prediction_seconds_mean']+x['solves'][key]['warm']['solve_seconds_including_assembly_mean'] for x in rows]))}
result = {'summary': summary, 'cases': rows,
          'timing_scope': 'Author FEM solve includes assembly and CG. Warm pipeline adds synchronized GPU prediction. Offline training is separate.'}
(ROOT/'results/evaluation.json').write_text(json.dumps(result, indent=2), encoding='utf8')

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'DejaVu Sans'],
                     'axes.unicode_minus': False, 'figure.dpi': 140})
fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
positions = np.arange(len(rows))
for ax, tol in zip(axes, config['comparison_plan']['absolute_tolerances']):
    key = str(tol)
    ax.bar(positions-.19, [x['solves'][key]['zero']['iterations'] for x in rows], .38, label='零初值', color='#d78d42')
    ax.bar(positions+.19, [x['solves'][key]['warm']['iterations'] for x in rows], .38, label='网络初值', color='#386f99')
    ax.set_xticks(positions, [str(x['geometry_seed']) for x in rows])
    ax.set_xlabel('独立测试几何种子'); ax.set_ylabel('CG迭代次数')
    ratio = summary['tolerances'][key]['ratio_of_mean_iterations']
    ax.set_title(f'绝对容差 {tol:g}，平均迭代次数比 {ratio:.2f}')
    ax.set_ylim(0, 1.30*max(x['solves'][key][name]['iterations'] for x in rows for name in ['zero', 'warm']))
    ax.legend(); ax.grid(axis='y', alpha=.2)
fig.savefig(ROOT/'results/iterations.png', dpi=180); plt.close(fig)
xy, tri, ref, prediction, solution = display
fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
norm = np.linalg.norm(ref, axis=1)
panels = [(norm, 'FEM参考位移大小'), (np.linalg.norm(prediction, axis=1), '预训练网络预测'),
          (np.linalg.norm(prediction-ref, axis=1), '预训练绝对误差'),
          (np.linalg.norm(solution, axis=1), '热启动收敛后位移'),
          (np.linalg.norm(solution-ref, axis=1), '热启动绝对误差')]
for panel_index, (ax, (values, title)) in enumerate(zip(axes.ravel(), panels)):
    limits = {'vmin': 0., 'vmax': float(norm.max())} if panel_index in [0, 1, 3] else {}
    image = ax.tripcolor(xy[:, 0], xy[:, 1], tri, values, shading='gouraud', cmap='viridis', **limits)
    fig.colorbar(image, ax=ax); ax.set_aspect('equal'); ax.set_title(title)
for name, label, color in [('zero', '零初值', '#d78d42'), ('warm', '网络初值', '#386f99')]:
    axes[1, 2].semilogy(rows[0]['solves']['0.001'][name]['residual_inf_history'], label=label, color=color)
axes[1, 2].set_title('预先选定的首个测试几何：种子32')
axes[1, 2].set_xlabel('迭代次数'); axes[1, 2].set_ylabel('绝对残差无穷范数'); axes[1, 2].legend()
fig.savefig(ROOT/'results/prediction.png', dpi=180); plt.close(fig)
print(json.dumps(summary, indent=2), flush=True)
