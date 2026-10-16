import json
from pathlib import Path
import numpy as np
from src.pipeline import SeedCounterPipeline, PipelineConfig

gt_path = Path("dataset/ground_truth/ground_truth.json")
with open(gt_path, "r", encoding="utf-8") as f:
    gt_data = json.load(f)

GROUND_TRUTH = {k: v["ground_truth"] for k, v in gt_data.items()}

files = sorted([p for p in Path('images/input').glob('*.*') if p.is_file()])

print('=' * 88)
print('AVALIAÇÃO DO BANCO DE TESTES COMPLETO - OTSU vs ADAPTIVE')
print('=' * 88)

pipe_otsu_ws = SeedCounterPipeline(PipelineConfig(
    segmentation_method='otsu',
    normalize_light=True,
    norm_method='background',
    use_watershed=True,
    min_area=15.0,
))

pipe_adapt_ws = SeedCounterPipeline(PipelineConfig(
    segmentation_method='adaptive',
    adaptive_block_size=51,
    adaptive_c=12.0,
    normalize_light=False,
    use_watershed=True,
    min_area=15.0,
))

results_table = []

for f in files:
    gt = GROUND_TRUTH.get(f.name)
    if not gt:
        continue
    
    r_otsu = pipe_otsu_ws.process(f)
    r_adapt = pipe_adapt_ws.process(f)
    
    err_otsu = (abs(r_otsu.count - gt) / gt) * 100.0
    err_adapt = (abs(r_adapt.count - gt) / gt) * 100.0
    
    results_table.append({
        'name': f.name,
        'gt': gt,
        'otsu_ws': r_otsu.count,
        'err_otsu': err_otsu,
        'adapt_ws': r_adapt.count,
        'err_adapt': err_adapt,
    })

print(f"{'Imagem':15s} | {'GT':3s} | {'Otsu + WS':9s} {'Erro %':7s} | {'Adaptive + WS':13s} {'Erro %':7s} | Melhor Método")
print('-' * 88)

for r in results_table:
    best_err = min(r['err_otsu'], r['err_adapt'])
    best_name = 'Otsu' if r['err_otsu'] <= r['err_adapt'] else 'Adaptive'
    status = f"{best_name} ({best_err:.1f}%)"
    print(f"{r['name']:15s} | {r['gt']:3d} | {r['otsu_ws']:4d}      {r['err_otsu']:6.2f}% | {r['adapt_ws']:4d}          {r['err_adapt']:6.2f}% | {status}")

print('-' * 88)
mape_otsu = np.mean([r['err_otsu'] for r in results_table])
mape_adapt = np.mean([r['err_adapt'] for r in results_table])

print(f"Erro Médio Percentual (MAPE):")
print(f"  - Otsu Corrigido + Watershed   : {mape_otsu:.2f}%")
print(f"  - Adaptive Ajustado + Watershed: {mape_adapt:.2f}%")
print('=' * 88)
