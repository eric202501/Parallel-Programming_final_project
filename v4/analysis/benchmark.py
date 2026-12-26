"""Validate the raw V0 files before forming latency and matched speedup tables."""
from collections import defaultdict
import math
from pathlib import Path
import statistics as st
import sys
from common import SHAPES, IMPLS, V4, BASE, groups, read, require, save

PAIRS = {
    'unrolling': ('v4_sr_u1', 'v4_sr'),
    'keep_striped': ('v4_sr','v4_sk'),
    'keep_packed': ('v4_pr','v4_pk'),
    'keep_float4': ('v4_fr','v4_fk'),
    'packing_recompute': ('v4_sr','v4_pr'),
    'packing_keep': ('v4_sk','v4_pk'),
    'vector_recompute': ('v4_pr','v4_fr'),
    'vector_keep': ('v4_pk','v4_fk'),
    'striped_to_float4_recompute': ('v4_sr','v4_fr'),
    'striped_to_float4_keep': ('v4_sk','v4_fk'),
}
RUNS = 9
SCOPES = {
    'sweep': lambda n,h: True,
    'large': lambda n,h: n>=512 and h>=4096,
    'few_long': lambda n,h: n<=32 and h>=4096,
    'many_short': lambda n,h: n>=512 and h<=1024,
}


def shape_key(row):
    return int(row['N']), int(row['H']), row['implementation']


def check_run(path):
    meta = Path(str(path)+'.meta.txt').read_text().splitlines()
    for line in ('Build type: Release', 'CUDA architectures: 75',
                 'GPU: NVIDIA GeForce GTX 1660 SUPER', 'Exit code: 0'):
        require(line in meta, f'{path}: missing {line}')
    require(not any('fast_math' in line for line in meta), f'{path}: fast_math')
    trial = defaultdict(dict)
    for row in read(str(path)+'.trials.csv'):
        samples = trial[shape_key(row), row['measurement']]
        i = int(row['trial'])
        t = float(row['us_per_invocation'])
        require(i not in samples and 1 <= i <= 7 and math.isfinite(t) and t > 0,
                f'{path}: duplicate/invalid trial {row}')
        samples[i] = t
    data = {}
    sequence = defaultdict(list)
    for row in read(path):
        key = shape_key(row)
        n, h, impl = key
        require(key not in data, f'{path}: duplicate {key}')
        require((row['status'],row['mode'],row['seed'],row['pattern'],row['baseline'],
                 row['warmup'],row['repeats'],row['trials']) ==
                ('PASS','bench','2026','random','','20','100','7'), f'{path}: invalid setup {key}')
        require(int(row['checked']) == n*h and int(row['failures']) == 0
                and float(row['max_tolerance_ratio']) <= 1 and
                math.isclose(float(row['epsilon']), 1e-6, rel_tol=1e-7)
                and float(row['atol']) == 1e-5 and float(row['rtol']) == 1e-4,
                f'{path}: validation {key}')
        for label, field in [('gpu_event','gpu_median_us'),('host_sync','host_median_us')]:
            samples = trial.pop((key,label), {})
            require(len(samples) == 7 and st.median(samples.values()) == float(row[field]),
                    f'{path}: {key} {label} trial mismatch')
        data[key] = float(row['gpu_median_us']), float(row['host_median_us'])
        sequence[n,h].append(impl)
    require(set(data) == {(n,h,i) for n,h in SHAPES for i in IMPLS} and not trial,
            f'{path}: missing or extra measurements')
    order = sequence[SHAPES[0]]
    require(all(seq == order for seq in sequence.values()), f'{path}: inconsistent order')
    return data, tuple(meta[2:15]), order


def quartiles(vals):
    return st.quantiles(vals,n=4,method='inclusive')


def aggregate(root):
    folder = root/'benchmark'
    require((folder/'PASS').is_file(), 'benchmark incomplete')
    envs, orders, all_runs = set(), [], []
    for run in range(1,RUNS+1):
        data, env, order = check_run(folder/f'run{run}.csv')
        envs.add(env)
        if orders:
            require(order == orders[-1][5:]+orders[-1][:5], 'run rotation failed')
        orders.append(order)
        all_runs.append(data)
    require(len(envs) == 1, 'different environments')
    out = root/'summary'
    latency, pairs = [], []
    for n,h in SHAPES:
        times = {impl:[d[n,h,impl][0] for d in all_runs] for impl in IMPLS}
        med = {impl:st.median(v) for impl,v in times.items()}
        for impl in IMPLS:
            x = times[impl]
            q1,t,q3 = quartiles(x)
            host = [d[n,h,impl][1] for d in all_runs]
            row = dict(n=n,h=h,impl=impl,runs=len(x),gpu_median_us=t,host_median_us=st.median(host),
                       p25_us=q1,p75_us=q3,min_us=min(x),max_us=max(x),iqr_pct=100*(q3-q1)/t,
                       effective_path=impl,groups=groups(impl,h) if impl in V4 else '')
            for base in BASE:
                row['speedup_vs_'+base] = med[base]/t
            latency.append(row)
        for name,(base,variant) in PAIRS.items():
            ratios = [a/b for a,b in zip(times[base],times[variant])]
            q1,p50,q3 = quartiles(ratios)
            speedup = med[base]/med[variant]
            # Descriptive robustness screen, not a significance test.
            label = ('faster' if speedup > 1.03 and q1 > 1 else
                     'slower' if speedup < 1/1.03 and q3 < 1 else 'unclear')
            pairs.append(dict(n=n,h=h,contrast=name,baseline=base,variant=variant,
                              speedup=speedup,paired_median=p50,paired_p25=q1,paired_p75=q3,
                              paired_min=min(ratios),paired_max=max(ratios),
                              wins=sum(x>1 for x in ratios),interpretation=label))
    save(out/'latency.csv',latency)
    save(out/'contrasts.csv',pairs)
    geos = []
    for name in PAIRS:
        scopes = SCOPES.copy()
        if name == 'unrolling':
            scopes['multiple_iterations'] = lambda n,h: h > 256
        for scope,match in scopes.items():
            subset = [r for r in pairs if r['contrast']==name and match(r['n'],r['h'])]
            geos.append(dict(contrast=name,scope=scope,shapes=len(subset),
                             geomean=st.geometric_mean(r['speedup'] for r in subset),
                             **{label:sum(r['interpretation']==label for r in subset)
                                for label in ('faster','slower','unclear')}))
    save(out/'geomeans.csv',geos)
    comparisons = []
    for impl in V4:
        for scope,match in SCOPES.items():
            sub = [r for r in latency if r['impl']==impl and match(r['n'],r['h'])]
            comparisons.append(dict(impl=impl,scope=scope,shapes=len(sub),**{
                'speedup_vs_'+b:st.geometric_mean(r['speedup_vs_'+b] for r in sub) for b in BASE}))
    save(out/'baselines.csv',comparisons)
    print(f'{RUNS} runs, {len(latency)} latency groups and {len(pairs)} paired contrasts')
    for r in geos:
        if r['scope']=='sweep':
            print(f"{r['contrast']:32} {r['geomean']:.3f}x")


if __name__ == '__main__':
    aggregate(Path(sys.argv[1]))
