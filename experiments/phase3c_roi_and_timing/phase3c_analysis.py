"""Generate fixed-rule qualitative examples and multi-case single-thread timing."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    REPO_ROOT,
    REPO_ROOT / "experiments" / "phase3a_denoising_controls",
    REPO_ROOT / "experiments" / "phase2_external_validation",
    REPO_ROOT / "experiments" / "phase1_9_ablation_confirmatory",
    REPO_ROOT / "experiments" / "phase1_model_development",
):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

from phase3a import (A5, CONTROL_SPECS, DATASETS, DOMAINS, METHODS, canonical, corrupted_pair,
                     load_json, prefilter, read_pairset, save_csv, write_json)
from phase2_core import build_phase2_runners, FROZEN_PHASE1_9_CONFIG
from src.baselines import GFFOriginalRunner
from src.evaluation import EdgeMetric
from src.fusion import FIXED_ALPHA, FusionPair, select_ablation_base as compute_ablation_base

import csv
import platform
import time
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.ndimage import uniform_filter, sobel, zoom


def runner_for(method, dataset):
    if method not in CONTROL_SPECS:
        return dict(build_phase2_runners(DOMAINS[dataset]))[method]
    kind, param, fusion = CONTROL_SPECS[method]
    backbone = GFFOriginalRunner() if fusion == 'GFF' else lambda a, b: FusionPair(a, b).fuse(FIXED_ALPHA)
    def run(a, b):
        ad, bd = prefilter(kind, param, a, b)
        return backbone(ad, bd)
    return run


def crop_coordinates(a, b, size=64):
    """Maximum mean clean-source gradient crop, constrained to a foreground center."""
    grad = sum(np.hypot(sobel(img, axis=0, mode='reflect'), sobel(img, axis=1, mode='reflect')) for img in (a,b))
    score = uniform_filter(grad, size=size, mode='reflect')
    half = size//2
    valid = (a > .05) | (b > .05)
    valid[:half] = False
    valid[-half:] = False
    valid[:, :half] = False
    valid[:, -half:] = False
    if not valid.any():
        y, x = np.array(a.shape)//2
    else:
        y, x = np.unravel_index(np.argmax(np.where(valid, score, -np.inf)), a.shape)
    return int(y-half), int(x-half), size


def visual_examples(data, results, output, lock):
    result = []
    for dataset in DATASETS:
        with (results / f'{dataset}_patient_scores.csv').open() as stream:
            scores = list(csv.DictReader(stream))
        per_case = {}; clean_case={}
        for row in scores:
            if row['reference'] == 'clean' and row['regime'] == 'overall':
                per_case.setdefault(row['case_id'], {})[row['method']] = float(row['qabf'])
            if row['reference']=='clean' and row['regime']=='clean':
                clean_case.setdefault(row['case_id'],{})[row['method']]=float(row['qabf'])
        # Fixed reference and ordering rule. No selection of visually favorable cases.
        ranked = sorted(per_case, key=lambda cid: (per_case[cid][A5]-per_case[cid]['GFF_original'], cid))
        if not ranked:
            raise ValueError('No case scores available')
        clean_worst=min(clean_case,key=lambda cid:(clean_case[cid][A5]-clean_case[cid]['GFF_original'],cid))
        noisy_condition='asym_rician_10_2' if dataset=='ixi' else 'ct_lowdose_mri_2pct'
        selections=[('lowest_A5_minus_GFF',ranked[0],noisy_condition), ('median_A5_minus_GFF',ranked[len(ranked)//2],noisy_condition), ('lowest_clean_A5_minus_GFF',clean_worst,'clean')]
        for label, cid, cond_name in selections:
            entry = next(e for e in lock['cases'][dataset] if e['case_id'] == cid)
            a, b = read_pairset(data, dataset, cid)[1]
            conditions = lock['conditions'][dataset]
            idx, cond = next((i,c) for i,c in enumerate(conditions) if c['name']==cond_name)
            an, bn = corrupted_pair(dataset, entry, 1, a, b, idx, cond)
            methods = ['GFF_original','A4_B2_GF_Gated', A5, 'Bilateral_GFF', 'NLM_GFF']
            outputs = [runner_for(m, dataset)(an,bn) for m in methods]
            imgs = ([a,b,an,bn] if cond_name!='clean' else [a,b])+outputs
            titles = (['Clean A','Clean B','Noisy A','Noisy B'] if cond_name!='clean' else ['Clean A','Clean B'])+[m.replace('_',' ') for m in methods]
            y,x,n = crop_coordinates(a,b)
            fig, ax = plt.subplots(2, len(imgs), figsize=(2.1*len(imgs),4.7))
            for j,(im,title) in enumerate(zip(imgs,titles)):
                ax[0,j].imshow(im, cmap='gray', vmin=0, vmax=1)
                ax[0,j].add_patch(Rectangle((x,y),n,n,fill=False,edgecolor='#ffcc39',linewidth=1.2))
                ax[0,j].set_title(title,fontsize=8)
                ax[1,j].imshow(im[y:y+n,x:x+n], cmap='gray', vmin=0, vmax=1)
                ax[0,j].axis('off'); ax[1,j].axis('off')
            fig.suptitle(f'{dataset.upper()} — {cid} — {label.replace("_"," ")}\n{cond_name}; fixed edge-focused ROI (not lesion annotated)',fontsize=11)
            fig.tight_layout()
            for ext in ('png','pdf'):
                fig.savefig(output / f'{dataset}_{label}.{ext}', dpi=220, bbox_inches='tight')
            plt.close(fig)
            # Source-referenced Q_AB/F inside the deterministic crop, descriptive only.
            em=EdgeMetric(a[y:y+n,x:x+n],b[y:y+n,x:x+n])
            for m,f in zip(methods,outputs):
                result.append({'dataset':dataset,'case_id':cid,'selection':label,'condition':cond_name,
                               'overall_A5_minus_GFF':per_case[cid][A5]-per_case[cid]['GFF_original'],
                               'clean_A5_minus_GFF':clean_case[cid][A5]-clean_case[cid]['GFF_original'],
                               'roi_y':y,'roi_x':x,'roi_size':n,'method':m,'roi_qabf':float(em(f[y:y+n,x:x+n]))})
            if dataset=='ixi' and label=='lowest_clean_A5_minus_GFF':
                pair=FusionPair(a,b); cfg=FROZEN_PHASE1_9_CONFIG['per_dataset']['brats']['params']; features=pair.fast_features()
                base,weight=compute_ablation_base(pair,'b2',gamma=cfg['gamma'],tau_n=cfg['tau_n'],base_win=cfg['base_win'],features=features)
                runners=dict(build_phase2_runners('brats'))
                f4,w4=runners['A4_B2_GF_Gated'].fuse_with_weights(a,b)
                f5,w5=runners[A5].fuse_with_weights(a,b)
                fig,axes=plt.subplots(1,6,figsize=(14,3.1))
                for ax,img,title in zip(axes,[a,b,base,w5,f4,f5],['Clean T1','Clean T2','B2 fused base','B2 source A weight','A4','A5']):
                    ax.imshow(img[y:y+n,x:x+n],cmap='gray',vmin=0,vmax=1);ax.set_title(title,fontsize=9);ax.axis('off')
                fig.suptitle(f'{cid}, clean: shared base-selection discontinuity diagnostic',fontsize=11)
                fig.tight_layout()
                for ext in ('png','pdf'):
                    fig.savefig(output/f'ixi_clean_switching_diagnostic.{ext}',dpi=220,bbox_inches='tight')
                plt.close(fig)
                write_json(output/'ixi_clean_switching_diagnostic.json',{'case_id':cid,'roi':[y,x,n],
                           'noise_proxy_a':features[0][0],'noise_proxy_b':features[1][0],
                           'tau_n':cfg['tau_n'],'identical_A4_A5_weights':bool(np.array_equal(w4,w5)),
                           'identical_recomputed_B2_weights':bool(np.array_equal(weight,w5)),
                           'interpretation':'Descriptive visual check; shared hard source-selection map may contribute to abrupt intensity transitions.'})
    save_csv(output/'illustrative_roi_metrics.csv',result)


def resize(img, size):
    if img.shape == (size,size):
        return img.copy()
    return zoom(img, size/img.shape[0], order=1, mode='reflect', prefilter=False)


def timing(data, output, lock, cases=5, sizes=(128,256,512), warmups=2, repeats=5):
    results=[]
    for dataset in DATASETS:
        entries=lock['cases'][dataset]
        idxs=np.linspace(0,len(entries)-1,cases,dtype=int)
        conditions=lock['conditions'][dataset]
        ci,cond=next((i,c) for i,c in enumerate(conditions) if c['name']=='asym_rician_10_2')
        runners={m:runner_for(m,dataset) for m in METHODS}
        for entry_idx in idxs:
            entry=entries[entry_idx];cid=entry['case_id']
            a,b=read_pairset(data,dataset,cid)[1]
            an,bn=corrupted_pair(dataset,entry,1,a,b,ci,cond)
            for size in sizes:
                ar,br=resize(an,size),resize(bn,size)
                for method,runner in runners.items():
                    for _ in range(warmups): runner(ar,br)
                    ms=[]
                    for _ in range(repeats):
                        start=time.perf_counter();runner(ar,br);ms.append((time.perf_counter()-start)*1000)
                    results.append({'dataset':dataset,'case_id':cid,'size':size,'method':method,
                                    'mean_ms':float(np.mean(ms)),'median_ms':float(np.median(ms)),
                                    'std_ms':float(np.std(ms)),'p10_ms':float(np.percentile(ms,10)),
                                    'p90_ms':float(np.percentile(ms,90))})
                print(f'Timing: {dataset} {cid} {size}',flush=True)
    save_csv(output/'timing_per_case.csv',results)
    summary=[]
    for dataset in DATASETS:
        for size in sizes:
            for method in METHODS:
                subset=[r for r in results if (r['dataset'],r['size'],r['method'])==(dataset,size,method)]
                means=[r['mean_ms'] for r in subset]
                summary.append({'dataset':dataset,'size':size,'method':method,'n_cases':len(subset),
                                'mean_case_ms':float(np.mean(means)),'sd_between_cases_ms':float(np.std(means)),
                                'median_case_ms':float(np.median(means))})
    save_csv(output/'timing_summary.csv',summary)
    cpu=platform.processor()
    if Path('/proc/cpuinfo').is_file():
        cpu=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),cpu)
    write_json(output/'timing_environment.json',{'cpu':cpu,'platform':platform.platform(),'cases_per_dataset':cases,
                'warmups':warmups,'repeats':repeats,'sizes':list(sizes),'thread_count_requested':1,
                'description':'Fusion alone; input resampling, disk I/O, registration and metric computation excluded. Same asymmetric condition across methods; synthetic rescaling for throughput test.'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase2-dir',type=Path,required=True)
    parser.add_argument('--phase3a-dir',type=Path,required=True)
    parser.add_argument('--out-dir',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--visual-only',action='store_true')
    args=parser.parse_args()
    out=args.out_dir;out.mkdir(parents=True,exist_ok=True)
    lock=load_json(args.phase3a_dir/'protocol_lock.json')
    visual_examples(args.phase2_dir,args.phase3a_dir/('smoke' if args.smoke else 'full'),out,lock)
    if not args.visual_only:
        timing(args.phase2_dir,out,lock,1 if args.smoke else 5,
               (256,) if args.smoke else (128,256,512),1 if args.smoke else 2,2 if args.smoke else 5)
