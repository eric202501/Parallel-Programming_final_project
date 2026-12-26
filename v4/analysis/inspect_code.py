"""Cross-check ptxas verbose output with the sm_75 code in the actual binary."""
from pathlib import Path
import re
import sys
from common import V4, require, save

# Integer layout, retention, compile-time group count, disable-unrolling flag.
NAME = re.compile(r'_ZN2v45fusedILi([012])ELb([01])ELi(\d+)ELb([01])EE')
FIELDS = re.compile(r'Function properties for (\S+)\s+(\d+) bytes stack frame, '
                    r'(\d+) bytes spill stores, (\d+) bytes spill loads\s+'
                    r'ptxas info\s*: Used (\d+) registers')


def inspect(path):
    props = {name: tuple(map(int, data)) for name, *data in
             FIELDS.findall((path/'ptxas.log').read_text())}
    usage = dict(re.findall(r'Function (\S+):\s+REG:(\d+)', (path/'resources.txt').read_text()))
    rows = {}
    for section in (path/'code.sass').read_text().split('Function : ')[1:]:
        name = section.splitlines()[0].strip()
        match = NAME.match(name)
        if not match:
            continue
        layout, keep, k, roll = map(int, match.groups())
        impl = 'v4_' + 'spf'[layout] + ('k' if keep else 'r') + ('_u1' if roll else '')
        stack, spills_st, spills_ld, regs = props[name]
        require(regs == int(usage[name]), f'ptxas vs binary register mismatch {name}')
        pre, between, post = section.split('BAR.SYNC')
        loads = [part.count('LDG.') for part in (pre, between, post)]
        stores = section.count('STG.')
        per = (1 if roll else k) * (4 if layout == 1 else 1)
        expected = [2*per, 0, (1 if keep else 3)*per]
        require(loads == expected and stores == per and post.count('STG.') == per,
                f'Unexpected LDG/STG {impl} K={k}: {loads}, {stores}')
        ops = re.findall(r'\b(?:LDG|STG)\.\S+', section)
        width = 128 if layout == 2 else 32
        require(all(('.128' in op) == (width == 128) and '.64' not in op for op in ops),
                f'Unexpected instruction width {impl} K={k}')
        rows[impl, k] = dict(impl=impl, groups=k, registers=regs, stack=stack,
            spill_store_bytes=spills_st, spill_load_bytes=spills_ld,
            static_ldl=section.count('LDL.'), static_stl=section.count('STL.'),
            global_bits=width, static_ldg_pre=loads[0], static_ldg_post=loads[2],
            static_stg=stores, barriers=2, symbol=name)
    expected = {(impl, k) for impl in V4 for k in (1,2,3,4,8,16,32,64)
                if impl.startswith('v4_s') or k <= 16}
    require(set(rows) == expected, 'Not all V4 template instantiations present')
    save(path/'kernels.csv', [rows[key] for key in sorted(rows)])
    print(f'{len(rows)} specializations: LDG, STG, width, registers and barriers checked')
    for row in rows.values():
        if any(row[f] for f in ('stack','spill_store_bytes','spill_load_bytes','static_ldl','static_stl')):
            print('Local memory or spill, investigate:', row)


if __name__ == '__main__':
    inspect(Path(sys.argv[1]))
