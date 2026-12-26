"""Audit V0 verification coverage and report fallback use for aligned V0 buffers."""
from collections import Counter
from pathlib import Path
import sys
from common import IMPLS, SHAPES, V4, read, require, save

EDGE_H = (1,31,32,33,127,129,255,257,767,769,1023,1025,4095,4097,8191,8193,16383,16385)
SPECIAL = ('zeros','cancellation','near_cancellation','constant','wide_range')


def path_for(impl,h):
    # V0 allocates each buffer separately with cudaMalloc. For offset tests use
    # the guard in tests/alignment.cu instead of assuming aligned base pointers.
    if h>16384:
        return 'generic_scalar_recompute'
    if h%4 and impl[3] in 'pf':
        return 'v4_s'+impl[-1]
    return impl


def verify(root):
    folder = root/'correctness'
    require((folder/'PASS').is_file(), 'No numerical verification')
    rows=read(folder/'full.csv')
    expected={(n,h,'random') for n,h in SHAPES}|{(3,h,'random') for h in EDGE_H}|{(7,257,p) for p in SPECIAL}
    seen=Counter()
    paths=[]
    summary=[]
    for r in rows:
        n,h,impl,pattern=int(r['N']),int(r['H']),r['implementation'],r['pattern']
        require(r['mode']=='verify' and r['status']=='PASS' and int(r['checked'])==n*h and
                r['seed']=='2026' and int(r['failures'])==0 and float(r['max_tolerance_ratio'])<=1
                and float(r['atol'])==1e-5 and float(r['rtol'])==1e-4 and
                abs(float(r['epsilon'])-1e-6)<1e-13, f'Failed validation {r}')
        seen[n,h,pattern,impl]+=1
        if impl in V4:
            effective = path_for(impl,h)
            require((n,h) not in SHAPES or impl == effective, f'Fallback on sweep {impl}, {h}')
            paths.append(dict(n=n,h=h,pattern=pattern,impl=impl,expected_path=effective))
    require(seen==Counter((*key,i) for key in expected for i in IMPLS),'Missing or duplicate cases')
    for impl in IMPLS:
        sub=[r for r in rows if r['implementation']==impl]
        summary.append(dict(impl=impl,passes=len(sub),elements=sum(int(r['checked']) for r in sub),
                            max_abs_error=max(float(r['max_abs_error']) for r in sub),
                            max_tolerance_ratio=max(float(r['max_tolerance_ratio']) for r in sub)))
    save(root/'summary/verification.csv',summary)
    save(root/'summary/paths.csv',paths)
    print('Verified',len(rows),'V0 cases. Compute Sanitizer:',(folder/'memcheck.status').read_text().strip())


if __name__=='__main__':
    verify(Path(sys.argv[1]))
