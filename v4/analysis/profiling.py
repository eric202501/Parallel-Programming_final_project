"""Read Nsight Compute base-unit CSV. No profiler latency is used for speedup."""
import csv
import math
import re
import sys
from pathlib import Path
from common import PROFILES, V4, groups, read, require, save

METRICS = {
    'grid': 'launch__grid_size',
    'block': 'launch__block_size',
    'regs': 'launch__registers_per_thread',
    'regs_allocated': 'launch__registers_per_thread_allocated',
    'blocks_limit_regs': 'launch__occupancy_limit_registers',
    'waves': 'launch__waves_per_multiprocessor',
    'occ_theory_pct': 'sm__maximum_warps_per_active_cycle_pct',
    'occ_achieved_pct': 'sm__warps_active.avg.pct_of_peak_sustained_active',
    'dram_read_bytes': 'dram__bytes_read.sum',
    'dram_write_bytes': 'dram__bytes_write.sum',
    'dram_gbps': 'dram__bytes.sum.per_second',
    'l1_hit_pct': 'l1tex__t_sector_hit_rate.pct',
    'l2_hit_pct': 'lts__t_sector_hit_rate.pct',
    'l2_read_hit_pct': 'lts__t_sector_op_read_hit_rate.pct',
    'global_ld': 'sass__inst_executed_global_loads',
    'global_st': 'sass__inst_executed_global_stores',
    'global_ld_sectors': 'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum',
    'global_st_sectors': 'l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum',
    'local_ld': 'sass__inst_executed_local_loads',
    'local_st': 'sass__inst_executed_local_stores',
    'local_ld_sectors': 'l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum',
    'local_st_sectors': 'l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum',
    'spill_instructions': 'sass__inst_executed_register_spilling',
    'long_scoreboard': 'smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio',
    'barrier': 'smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio',
}


def parse_raw(path):
    with path.open(newline='') as f:
        rows = list(csv.reader(line for line in f if not line.startswith('==')))
    require(len(rows) == 3, f'{path}: expected one kernel with header and unit rows')
    header, units, values = rows
    require(len(header) == len(units) == len(values), f'{path}: incomplete CSV')
    raw = dict(zip(header, values))
    unit = dict(zip(header, units))
    info = {'kernel':raw['Kernel Name']}
    for field,metric in METRICS.items():
        require(metric in raw and raw[metric].strip() not in ('', 'n/a'), f'{path}: missing {metric}')
        v = float(raw[metric].replace(',',''))
        require(math.isfinite(v), f'{path}: nonfinite {metric}')
        if field == 'dram_gbps':
            require(unit[metric] in ('byte/s','byte/second'), f'{path}: unexpected throughput units')
            v /= 1e9
        elif field.endswith('_bytes'):
            require(unit[metric] == 'byte', f'{path}: expected bytes')
        info[field] = v
    return info


def summarize(root):
    directory = root/'profiling'
    require((directory/'PASS').exists(), 'incomplete profiling')
    resources = {(r['impl'],int(r['groups'])):r for r in read(root/'compiler/kernels.csv')}
    output = []
    for n,h in PROFILES:
        for impl in V4+('v3b256',):
            file = directory/f'{impl}_N{n}_H{h}.csv'
            info = parse_raw(file)
            require(info['grid'] == n and info['block'] == 256, f'{file}: wrong launch shape')
            log = file.with_suffix('.log').read_text()
            require('GPU PASS=1 | FAIL=0 | ERROR=0' in log and f'{impl}: PASS' in log
                    and f'N={n} H={h} | pattern=random' in log and 'seed: 2026' in log,
                    f'{file}: missing profile verification')
            passes = re.search(r'(\d+) passes',log)
            row = dict(n=n,h=h,impl=impl,passes=passes[1] if passes else '',**info)
            if impl in V4:
                k = groups(impl,h)
                require(info['regs'] == int(resources[impl,k]['registers']), f'{file}: register mismatch')
                template = ('spf'.index(impl[3]), int(impl.endswith('k')), k, int(impl.endswith('_u1')))
                symbol = 'fused<' + ', '.join(map(str,template)) + '>'
            else:
                symbol = 'block_row_kernel<256>'
            require(symbol in info['kernel'], f'{file}: expected {symbol}, got {info["kernel"]}')
            vectors = 4 if impl.startswith('v4_f') else 1
            # These shapes contain only full active warps in each memory instruction.
            require(h % (32*vectors) == 0, 'partial memory warps require a different model')
            row['expected_st'] = n*h//(32*vectors)
            row['expected_ld'] = (3 if impl.endswith('k') else 5)*row['expected_st']
            row['counts_match'] = (info['global_ld'] == row['expected_ld'] and
                                   info['global_st'] == row['expected_st'])
            row['dram_copies'] = (info['dram_read_bytes']+info['dram_write_bytes'])/(4*n*h)
            row['ld_sectors_per_inst'] = info['global_ld_sectors']/info['global_ld']
            row['st_sectors_per_inst'] = info['global_st_sectors']/info['global_st']
            output.append(row)
    save(root/'summary/profiling.csv',output)
    mismatches = [r for r in output if not r['counts_match']]
    for r in mismatches:
        print('Check dynamic instructions:',r['impl'],r['n'],r['h'],r['global_ld'],r['global_st'])
    locals_seen = sum(any(r[k] for k in ('local_ld','local_st','local_ld_sectors','local_st_sectors'))
                      for r in output)
    print(f"{len(output)} profiles, {len(mismatches)} instruction-count deviations, "
          f"{locals_seen} local-memory cases, "
          f"{sum(r['spill_instructions']>0 for r in output)} spill cases")


if __name__ == '__main__':
    summarize(Path(sys.argv[1]))
