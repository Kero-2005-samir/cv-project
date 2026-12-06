"""Phase 3A: locked denoise-then-fuse controls on existing Phase 2 cohorts."""
from __future__ import annotations

import os
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'

import argparse
import concurrent.futures
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy

ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    REPO_ROOT,
    REPO_ROOT / "experiments" / "phase2_external_validation",
    REPO_ROOT / "experiments" / "phase1_9_ablation_confirmatory",
    REPO_ROOT / "experiments" / "phase1_model_development",
):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

from src.baselines import DenoiseThenPatelRunner, GFFOriginalRunner
from src.evaluation import EdgeMetric, apply_holm_correction, compute_all_metrics, paired_stats
from src.fusion import FIXED_ALPHA, FusionPair
from phase2_core import (METRIC_KEYS, PHASE2_METHODS, SEED_BASE_PHASE2,
                         build_phase2_runners, corrupt_modality, frozen_config_sha256,
                         get_noise_conditions, verify_frozen_config_matches_disk,
                         verify_numerical_parity_with_phase19)

DATASETS = ('ixi', 'ct_mri')
DOMAINS = {'ixi': 'brats', 'ct_mri': 'harvard'}
A5 = 'A5_B2_GF_Ridge'
CONTROL_SPECS = {
    'Bilateral_Patel': ('bilateral', 0.06, 'Patel'),
    'Bilateral_GFF': ('bilateral', 0.06, 'GFF'),
    'NLM_Patel': ('nlm_blind', 1.0, 'Patel'),
    'NLM_GFF': ('nlm_blind', 1.0, 'GFF'),
}
METHODS = PHASE2_METHODS + list(CONTROL_SPECS)
ROOT = Path(__file__).resolve().parent


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def lock_protocol(data, output):
    data, output = Path(data), Path(output)
    if data.resolve() == output.resolve() or data.resolve() in output.resolve().parents:
        raise ValueError('Use an output folder outside the original Phase 2 folder.')
    original = load_json(data / 'protocol_lock.json')
    disk = verify_frozen_config_matches_disk()
    parity = verify_numerical_parity_with_phase19()
    if not disk['disk_file_checked'] or original['frozen_model_sha256'] != frozen_config_sha256():
        raise ValueError('Frozen model / Phase 2 protocol mismatch')
    if any(v['status'] != 'EXACT_PARITY' for v in parity['domains'].values()):
        raise ValueError('Frozen numerical parity failed')
    archived_config = load_json(data / 'frozen_model_config.json')
    config_digest = hashlib.sha256(json.dumps(archived_config, sort_keys=True).encode()).hexdigest()
    if config_digest != original['frozen_model_sha256']:
        raise ValueError('Archived Phase 2 frozen config mismatch')
    if original['seed_base'] != SEED_BASE_PHASE2 or original['methods'] != PHASE2_METHODS:
        raise ValueError('Phase 2 seed/method mismatch')
    manifests = {}
    for dataset in DATASETS:
        if canonical(original['conditions'][dataset]) != canonical(get_noise_conditions(dataset)):
            raise ValueError(f'{dataset}: original condition list mismatch')
        entries = load_json(data / f'{dataset}_manifest.json')['included']
        if len(entries) != 35 or len({e['case_id'] for e in entries}) != 35:
            raise ValueError(f'{dataset}: expected 35 unique verified cases')
        manifests[dataset] = []
        for entry in entries:
            cid = entry['case_id']
            if Path(cid).name != cid:
                raise ValueError('Invalid case ID')
            npz = data / 'preprocessed' / dataset / (cid + '.npz')
            old = data / 'checkpoints' / dataset / (cid + '.json')
            manifests[dataset].append({'case_id': cid, 'uid': entry['uid'],
                                       'npz_sha256': hash_file(npz), 'checkpoint_sha256': hash_file(old)})
    lock = {'phase': '3A_denoise_then_fuse', 'version': 1,
            'phase2_protocol_sha256': hash_file(data / 'protocol_lock.json'),
            'frozen_model_sha256': original['frozen_model_sha256'], 'seed_base': SEED_BASE_PHASE2,
            'conditions': original['conditions'], 'methods': METHODS,
            'controls': {k: list(v) for k, v in CONTROL_SPECS.items()},
            'denoiser_gate': 0.015, 'metrics': METRIC_KEYS, 'cases': manifests,
            'numpy': np.__version__, 'scipy': scipy.__version__,
            'source_hashes': {p.name: hash_file(p) for p in sorted(ROOT.glob('*.py'))},
            'analysis': 'Post-hoc extension of Phase 2; parameters fixed before new control evaluation. No external tuning.'}
    lock_path = output / 'protocol_lock.json'
    if lock_path.exists() and canonical(load_json(lock_path)) != canonical(lock):
        raise ValueError('Protocol differs from existing checkpoints; use a fresh output directory.')
    if not lock_path.exists():
        write_json(lock_path, lock)
    return lock


def corrupted_pair(dataset, entry, slice_index, a, b, cond_index, cond):
    offset = 1000000 if dataset == 'ct_mri' else 0
    seed = SEED_BASE_PHASE2 + offset + int(entry['uid']) * 1000 + slice_index * 50 + cond_index
    rng = np.random.default_rng(seed)
    return (corrupt_modality(a, *cond['modA'], rng), corrupt_modality(b, *cond['modB'], rng))


def prefilter(kind, param, a, b):
    denoiser = DenoiseThenPatelRunner(kind, param, gated=True, noise_floor=0.015)
    return tuple(np.clip(denoiser._denoise_one(img), 0.0, 1.0) for img in (a, b))


def controls_for_pair(a, b):
    gff = GFFOriginalRunner()
    for kind, param, prefix in [('bilateral', 0.06, 'Bilateral'), ('nlm_blind', 1.0, 'NLM')]:
        ad, bd = prefilter(kind, param, a, b)
        yield prefix + '_Patel', FusionPair(ad, bd).fuse(FIXED_ALPHA)
        yield prefix + '_GFF', gff(ad, bd)


def validate_rows(payload, cid, conditions, methods):
    expected = {(s, c['name'], m) for s in range(3) for c in conditions for m in methods}
    if payload['case_id'] != cid:
        raise ValueError(f'{cid}: checkpoint case ID mismatch')
    groups = {c['name']: c['group'] for c in conditions}
    for key in ['clean', 'noisy']:
        rows = payload[key]
        keys = {(r['slice_index'], r['condition'], r['method']) for r in rows}
        if keys != expected or len(rows) != len(expected):
            raise ValueError(f'{cid}: incomplete or duplicated {key} checkpoint rows')
        for r in rows:
            if r['case_id'] != cid or r['group'] != groups[r['condition']] or not all(np.isfinite(r[k]) for k in METRIC_KEYS):
                raise ValueError(f'{cid}: invalid checkpoint row')


def read_pairset(data, dataset, cid):
    with np.load(data / 'preprocessed' / dataset / (cid + '.npz'), allow_pickle=False) as obj:
        pairs = np.asarray(obj['pairs'], dtype=np.float64)
    if pairs.shape != (3, 2, 256, 256) or not np.isfinite(pairs).all() or pairs.min() < 0 or pairs.max() > 1:
        raise ValueError(f'{cid}: invalid preprocessed image shape or range')
    return pairs


def verify_archived_scores(data, lock):
    """Reproduce all 8 metrics on a clean and a corrupted slice in each cohort."""
    checks = []
    for dataset in DATASETS:
        entry = lock['cases'][dataset][0]
        cid = entry['case_id']
        old = load_json(data / 'checkpoints' / dataset / (cid + '.json'))
        a, b = read_pairset(data, dataset, cid)[0]
        conditions = lock['conditions'][dataset]
        validate_rows(old, cid, conditions, PHASE2_METHODS)
        old_index = {(typ, r['slice_index'], r['condition'], r['method']): r
                     for typ in ('clean', 'noisy') for r in old[typ]}
        max_error = 0.0
        for cond_index in (0, 4):
            cond = conditions[cond_index]
            an, bn = corrupted_pair(dataset, entry, 0, a, b, cond_index, cond)
            for name, runner in build_phase2_runners(DOMAINS[dataset]):
                f = runner(an, bn)
                for typ, ref in [('clean', (a, b)), ('noisy', (an, bn))]:
                    actual = compute_all_metrics(*ref, f)
                    expected = old_index[typ, 0, cond['name'], name]
                    max_error = max(max_error, *(abs(actual[k]-expected[k]) for k in METRIC_KEYS))
        if max_error > 1e-6:
            raise RuntimeError(f'{dataset}: Phase 2 archived metrics differ by {max_error:.3g}; check runtime and code before pooling.')
        checks.append({'dataset': dataset, 'case_id': cid, 'max_absolute_metric_error': max_error})
    return checks


def evaluate_subject(task):
    dataset, entry, data, output, conditions, lock_id = task
    cid = entry['case_id']
    path = output / 'checkpoints' / dataset / (cid + '.json')
    if path.exists():
        result = load_json(path)
        if result['protocol_id'] != lock_id:
            raise ValueError(f'{cid}: stale checkpoint')
        validate_rows(result, cid, conditions, CONTROL_SPECS)
        return dataset, cid, True, 0.0
    start = time.perf_counter()
    result = {'case_id': cid, 'protocol_id': lock_id, 'clean': [], 'noisy': []}
    for s, (a, b) in enumerate(read_pairset(data, dataset, cid)):
        clean_metric = EdgeMetric(a, b)
        for idx, cond in enumerate(conditions):
            an, bn = corrupted_pair(dataset, entry, s, a, b, idx, cond)
            noisy_metric = EdgeMetric(an, bn)
            for method, fused in controls_for_pair(an, bn):
                base = {'case_id': cid, 'slice_index': s, 'condition': cond['name'],
                        'group': cond['group'], 'method': method}
                result['clean'].append({**base, **compute_all_metrics(a, b, fused, clean_metric)})
                result['noisy'].append({**base, **compute_all_metrics(an, bn, fused, noisy_metric)})
    validate_rows(result, cid, conditions, CONTROL_SPECS)
    write_json(path, result)
    return dataset, cid, False, time.perf_counter() - start


def save_csv(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(data, output, lock, entries, report_dir):
    report_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for dataset in DATASETS:
        cases = entries[dataset]
        conditions = lock['conditions'][dataset]
        groups = {'overall': [c['name'] for c in conditions]}
        groups.update({g: [c['name'] for c in conditions if c['group'] == g]
                       for g in dict.fromkeys(c['group'] for c in conditions)})
        groups.update({f"condition_{c['name']}": [c['name']] for c in conditions})
        scores = {}
        stats = []
        for typ in ('clean', 'noisy'):
            for entry in cases:
                cid = entry['case_id']
                old = load_json(data / 'checkpoints' / dataset / (cid + '.json'))
                new = load_json(output / 'checkpoints' / dataset / (cid + '.json'))
                validate_rows(old, cid, conditions, PHASE2_METHODS)
                validate_rows(new, cid, conditions, CONTROL_SPECS)
                indexed = {(r['slice_index'], r['condition'], r['method']): r for r in old[typ]+new[typ]}
                for group, names in groups.items():
                    for method in METHODS:
                        scores[typ, group, method, cid] = {
                            metric: float(np.mean([indexed[s, condition, method][metric]
                                                   for condition in names for s in range(3)])) for metric in METRIC_KEYS}
            for group in groups:
                rows = [{'method': method, **{metric: float(np.mean([scores[typ, group, method, e['case_id']][metric]
                                                                     for e in cases])) for metric in METRIC_KEYS}}
                        for method in METHODS]
                suffix = '' if typ == 'clean' else '_vs_noisy'
                save_csv(report_dir / f'{dataset}_{group}{suffix}.csv', rows)
                if typ == 'clean' and group == 'overall':
                    summary[dataset] = {'n_cases': len(cases), 'overall': rows}
                if typ == 'clean' and not group.startswith('condition_'):
                    for method in METHODS:
                        if method == A5:
                            continue
                        for metric in (METRIC_KEYS if group == 'overall' else ['qabf']):
                            def get(m):
                                return {e['case_id']: scores[typ, group, m, e['case_id']][metric] for e in cases}
                            # SF and entropy are descriptive: higher is not inherently better.
                            st = paired_stats(get(A5), get(method), f'A5 vs {method} [{metric}]')
                            stats.append({'regime': group, 'method': A5, 'comparator': method, 'metric': metric, **st})
        overall = [r for r in stats if r['regime'] == 'overall']
        regime = [r for r in stats if r['regime'] != 'overall']
        apply_holm_correction(overall, out_key='holm_p_full_family')
        apply_holm_correction(regime, out_key='holm_p_full_family')
        save_csv(report_dir / f'{dataset}_significance.csv', overall)
        save_csv(report_dir / f'{dataset}_regime_significance.csv', regime)
        save_csv(report_dir / f'{dataset}_patient_scores.csv', [
            {'reference': key[0], 'regime': key[1], 'method': key[2], 'case_id': key[3], **value}
            for key, value in scores.items()])
        summary[dataset]['significance'] = overall
    return summary


def plot_results(summary, report_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, dataset in zip(axes, DATASETS):
        rows = summary[dataset]['overall']
        names = [r['method'].replace('_', ' ') for r in rows]
        colors = ['#168477' if r['method'] == A5 else '#647e9a' if r['method'] in CONTROL_SPECS else '#a7b1bd' for r in rows]
        ax.barh(names[::-1], [r['qabf'] for r in rows][::-1], color=colors[::-1])
        ax.set_xlabel('Q_AB/F (uncorrupted source reference)')
        ax.set_title(f'{dataset.upper()} (N={summary[dataset]["n_cases"]})')
        ax.set_xlim(0, 1)
        ax.grid(axis='x', alpha=.2)
    fig.tight_layout()
    for suffix in ['png', 'pdf']:
        fig.savefig(report_dir / f'phase3a_overall.{suffix}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def write_report(summary, report_dir, smoke, checks):
    lines = ['# Phase 3A — Denoise-then-fuse controls', '',
             '**SMOKE TEST ONLY — descriptive results, not publication evidence.**' if smoke else '**Full-cohort experiment — post-hoc extension of Phase 2.**', '',
             'A5 and the original four reference methods are unchanged. The archived Phase 2 scores were reused after score parity checks. Four additional controls use the same corrupted pairs and reference metrics. Parameters were fixed before control evaluation; no external tuning.', '',
             'Bilateral: radius 4, spatial sigma 2, range sigma 0.06. NLM: 5-pixel patch, 11-pixel search, h = max(noise estimate − 0.015, 0.001) with gate at 0.015. Both use the existing Phase 1 denoiser implementation, followed by Patel (alpha=0) or GFF. These are denoising controls, not modern learned SOTA comparators.', '',
             'SF and entropy are descriptive; larger values can also reflect noise.', '',
             '## Archive parity', '', *[f'- {r["dataset"]}: max metric error {r["max_absolute_metric_error"]:.3g}' for r in checks], '']
    for dataset in DATASETS:
        s = summary[dataset]
        lines += [f'## {dataset.upper()} (N={s["n_cases"]})', '', '| Method | Q_AB/F | NMI | SSIM | VIF |', '|---|---:|---:|---:|---:|']
        for r in s['overall']:
            lines.append(f'| {r["method"]} | {r["qabf"]:.6f} | {r["nmi"]:.6f} | {r["ssim"]:.6f} | {r["vif"]:.6f} |')
        lines += ['', '| A5 vs control | Q_AB/F difference | 95% bootstrap CI | Holm p | Wins/losses/ties |', '|---|---:|---|---:|---|']
        for r in s['significance']:
            if r['metric'] == 'qabf' and r['comparator'] in CONTROL_SPECS:
                lines.append(f'| {r["comparator"]} | {r["mean_diff"]:+.6f} | [{r["ci_lo"]:+.6f}, {r["ci_hi"]:+.6f}] | {r["holm_p_full_family"]:.4g} | {r["wins"]}/{r["losses"]}/{r["ties"]} |')
        lines += ['', 'Primary Holm family: all overall A5-versus-other method contrasts across eight metrics. Regime-specific Q_AB/F contrasts use a separate Holm family. See CSVs for all metrics and condition-level scores.', '']
    (report_dir / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def run(data, output, smoke=False, jobs=1):
    data, output = Path(data).resolve(), Path(output).resolve()
    lock = lock_protocol(data, output)
    lock_id = hashlib.sha256(canonical(lock).encode()).hexdigest()
    checks = verify_archived_scores(data, lock)
    print('Archive parity:', checks, flush=True)
    entries = {dataset: lock['cases'][dataset][:2] if smoke else lock['cases'][dataset] for dataset in DATASETS}
    tasks = [(dataset, e, data, output, lock['conditions'][dataset], lock_id)
             for dataset in DATASETS for e in entries[dataset]]
    begin = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as executor:
        futures = [executor.submit(evaluate_subject, task) for task in tasks]
        for i, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            dataset, cid, cached, seconds = future.result()
            print(f'[{i}/{len(tasks)}] {dataset} {cid}: {"resumed" if cached else f"{seconds:.1f}s, checkpointed"}', flush=True)
    report_dir = output / ('smoke' if smoke else 'full')
    summary = summarize(data, output, lock, entries, report_dir)
    plot_results(summary, report_dir)
    write_report(summary, report_dir, smoke, checks)
    write_json(report_dir / 'summary.json', {'smoke': smoke, 'protocol_id': lock_id,
               'seconds': time.perf_counter()-begin,'platform': platform.platform(),
               'parity': checks, 'datasets': summary})
    print(f'Done: {report_dir / "REPORT.md"}', flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase2-dir', required=True, type=Path)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    run(args.phase2_dir, args.out_dir, args.smoke, args.jobs)
