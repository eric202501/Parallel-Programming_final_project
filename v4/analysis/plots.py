"""Generate standalone SVG charts and an offline report from checked measurements."""
import math
from html import escape
from pathlib import Path
import sys
from common import NS, HS, SHAPES, V4, PROFILES, read

INK = '#172d40'
MUTED = '#52657b'
RULE = '#dce4ea'
BLUE = '#126590'
TEAL = '#008372'
ORANGE = '#bd581c'
COLORS = ['#697994',BLUE,ORANGE,'#7251ae',TEAL]
FONT = 'system-ui, sans-serif'


def label(x,y,s,size=13,fill=INK,anchor='start',weight=400):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(str(s))}</text>')


def rect(x,y,w,h,color,tip='',radius=2):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}">'
            f'<title>{escape(tip)}</title></rect>')


def svg(title,w,h,parts):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" font-family="{FONT}"><title>{escape(title)}</title>'
            + rect(0,0,w,h,'#ffffff') + label(24,33,title,18,weight=650)
            + '\n'.join(parts) + '</svg>\n')


def heatmap(title,rows):
    data = {(int(r['n']),int(r['h'])):r for r in rows}
    pre = rows[0]
    parts = [label(24,57,f"{pre['baseline']} / {pre['variant']}  ·  GPU event 中位數比值",13,MUTED),
             label(93,92,'N  /  H',13,MUTED,'end')]
    for j,h in enumerate(HS):
        parts.append(label(165+108*j,92,h,13,MUTED,'middle'))
    for i,n in enumerate(NS):
        y = 105+46*i
        parts.append(label(93,y+26,n,13,MUTED,'end'))
        for j,h in enumerate(HS):
            x = 112+108*j
            r = data[n,h]
            v = float(r['speedup'])
            s = r['interpretation']
            neutral = s == 'unclear'
            strength = min(1, abs(math.log2(v))/.65)
            rgb = (0,115,103) if v>1 else (171,65,17)
            alpha = .23+.77*strength
            bg = '#edf1f5' if neutral else '#'+''.join(f'{round(255*(1-alpha)+c*alpha):02x}' for c in rgb)
            tip = (f"N={n}, H={h}, {r['wins']}/9 wins, paired IQR "
                   f"{float(r['paired_p25']):.3f}–{float(r['paired_p75']):.3f}")
            parts.append(rect(x,y,104,42,bg,tip,4))
            parts.append(label(x+52,y+26,f'{v:.3f}×',14,
                               'white' if not neutral and alpha > .70 else INK,'middle',600))
    parts.append(label(24,411,'綠色為分母較快，橘色為分母較慢。灰色代表差距小或配對結果不穩定。',13,MUTED))
    return svg(title,900,433,parts)


def latency_chart(data):
    variants = ('v3','v4_sr','v4_sk','v4_fr','v4_fk')
    parts = [label(24,57,'GPU event，單次完整運算的 µs。Y 軸採對數刻度，H 採離散刻度。',13,MUTED)]
    for j,impl in enumerate(variants):
        x = 105+170*j
        parts += [rect(x,78,18,4,COLORS[j]),label(x+25,85,impl)]
    times = [data[n,h,i] for n,h in SHAPES for i in variants]
    lower,upper = math.floor(math.log10(min(times))),math.ceil(math.log10(max(times)))
    for idx,n in enumerate(NS):
        left,top=76+480*(idx%2),148+262*(idx//2)
        parts.append(label(left,top-17,f'N = {n}',15,weight=600))
        def ypos(v):
            return top+174*(upper-math.log10(v))/(upper-lower)
        for t in range(lower,upper+1):
            y=ypos(10**t)
            parts.extend([rect(left,y,376,1,RULE),label(left-10,y+4,10**t,11,MUTED,'end')])
        for j,h in enumerate(HS):
            parts.append(label(left+62*j,top+195,h,11,MUTED,'middle'))
        for c,impl in enumerate(variants):
            coords = [(left+62*j,ypos(data[n,h,impl])) for j,h in enumerate(HS)]
            points = ' '.join(f'{x},{y:.2f}' for x,y in coords)
            dash = 'stroke-dasharray="6 3"' if impl in ('v3','v4_fr') else ''
            parts.append(f'<polyline fill="none" points="{points}" stroke="{COLORS[c]}" stroke-width="2" {dash}/>')
            for h,(x,y) in zip(HS,coords):
                parts.append(f'<circle cx="{x}" cy="{y:.2f}" r="3" fill="{COLORS[c]}">'
                             f'<title>{impl} N={n} H={h} {data[n,h,impl]:.3f} µs</title></circle>')
    return svg('Latency 隨 H 的變化',970,890,parts)


def hardware(title,profiles,values,legend,unit,fmt,stack=False):
    parts = [label(24,59,'N = 2048   ·   '+unit,13,MUTED)]
    for j,text in enumerate(legend):
        parts.extend([rect(470+200*j,47,15,11,[BLUE,ORANGE][j]),label(492+200*j,58,text)])
    hs = [h for n,h in PROFILES if n == 2048]
    impls = V4+('v3b256',)
    data = {(h,i):values(profiles[2048,h,i]) for h in hs for i in impls}
    limit = 100 if unit=='%' else max((sum(v) if stack else max(v)) for v in data.values())
    for idx,h in enumerate(hs):
        x,y = 18+465*(idx%2),100+262*(idx//2)
        parts.append(label(x+4,y,f'H = {h}',15,weight=650))
        for t,i in enumerate(impls):
            by=y+16+t*27
            parts.append(label(x+80,by+13,i,12,anchor='end'))
            vals=data[h,i]
            start=x+90
            for j,v in enumerate(vals):
                length=v/limit*219
                dy=0 if stack else 9*j
                tip=f'{i} {legend[j]} {v:.4g}'
                parts.append(rect(start,by+dy,length,16 if stack else 7,[BLUE,ORANGE][j],tip,1))
                if stack:
                    start+=length
            parts.append(label(x+320,by+13,' / '.join(format(v,fmt) for v in vals),12))
    return svg(title,950,880,parts)


def generate(root):
    folder=root/'summary'
    out=root/'figures'
    out.mkdir(exist_ok=True)
    latency={(int(r['n']),int(r['h']),r['impl']):float(r['gpu_median_us']) for r in read(folder/'latency.csv')}
    contrasts=read(folder/'contrasts.csv')
    profiles={(int(r['n']),int(r['h']),r['impl']):r for r in read(folder/'profiling.csv')}
    charts=[]
    def write(name,content):
        (out/(name+'.svg')).write_text(content)
        charts.append(name)

    comparisons = [
        ('keep_striped','Retention · Striped scalar'),
        ('keep_packed','Retention · Packed scalar'),
        ('keep_float4','Retention · float4'),
        ('vector_recompute','128-bit 存取 · Recompute'),
        ('vector_keep','128-bit 存取 · Retention'),
        ('packing_recompute','Striped → packed scalar · Recompute'),
        ('packing_keep','Striped → packed scalar · Retention'),
        ('striped_to_float4_recompute','Striped scalar → float4 · Recompute'),
        ('striped_to_float4_keep','Striped scalar → float4 · Retention'),
        ('unrolling','Loop unrolling · Striped scalar recompute')]
    for name,title in comparisons:
        write(name,heatmap(title,[r for r in contrasts if r['contrast']==name]))
    write('latency',latency_chart(latency))

    def pair(a,b,div=1):
        return lambda r: (float(r[a])/div,float(r[b])/div)
    write('registers',hardware('Registers per thread',profiles,pair('regs','regs_allocated'),
                                 ('Used','Allocated'),'registers/thread','.0f'))
    write('occupancy',hardware('Occupancy',profiles,pair('occ_theory_pct','occ_achieved_pct'),
                                ('Theoretical','Achieved'),'%','.1f'))
    write('traffic',hardware('DRAM traffic',profiles,pair('dram_read_bytes','dram_write_bytes',2**20),
                              ('Read','Write'),'MiB per kernel','.2f',True))
    write('throughput',hardware('DRAM throughput',profiles,lambda r:(float(r['dram_gbps']),),
                                ('Read + write',),'GB/s · Nsight Compute','.1f',True))
    write('cache',hardware('L2 sector hit rate',profiles,pair('l2_hit_pct','l2_read_hit_pct'),
                            ('All','Read only'),'%','.2f'))
    write('instructions',hardware('Global memory instructions',profiles,
            lambda r:tuple(float(r[k])*32/(int(r['n'])*int(r['h'])) for k in ('global_ld','global_st')),
            ('LDG','STG'),'warp instructions / 32 elements','.2f',True))
    write('sectors',hardware('L1/TEX global memory sectors',profiles,
            lambda r:tuple(float(r[k])*32/(int(r['n'])*int(r['h'])) for k in ('global_ld_sectors','global_st_sectors')),
            ('Load','Store'),'sectors / 32 elements','.2f',True))
    geo={(r['contrast'],r['scope']):r for r in read(folder/'geomeans.csv')}
    table=''
    for name,title in comparisons:
        all_cases=geo[name,'sweep']
        large=geo[name,'large']
        table+=(f'<tr><td><a href="{name}.svg">{title}</a></td>'
                f'<td>{float(all_cases["geomean"]):.3f}×</td>'
                f'<td>{float(large["geomean"]):.3f}×</td>'
                f'<td>{all_cases["faster"]} / {all_cases["slower"]} / {all_cases["unclear"]}</td></tr>')
    def card(name):
        return f'<a href="{name}.svg"><img loading="lazy" src="{name}.svg" alt="{name}"></a>\n'
    baselines=read(folder/'baselines.csv')
    reference=('v1','v2','v3b256','v3')
    header=''.join(f'<th>{b}</th>' for b in reference)
    body=''
    for r in baselines:
        if r['scope'] != 'sweep':
            continue
        ratios=''.join(f'<td>{float(r["speedup_vs_"+b]):.3f}×</td>' for b in reference)
        body+=f'<tr><td>{r["impl"]}</td>{ratios}</tr>'
    cards=f'''<details><summary>相對 V1、V2、V3 的加速比</summary>
<p>42 組幾何平均，欄位時間除以列中 V4 的時間。v3b256 固定每列 256 threads，v3 依原有 policy 選擇 mapping。</p>
<div><table><thead><tr><th>V4 版本</th>{header}</tr></thead><tbody>{body}</tbody></table></div></details>'''
    sections = [('Retention', [key for key,_ in comparisons if key.startswith('keep_')]),
                ('存取寬度、mapping 與展開', [key for key,_ in comparisons if not key.startswith('keep_')]),
                ('各尺寸的 GPU latency', ['latency']),
                ('Registers 與 occupancy', ['registers','occupancy']),
                ('記憶體流量、吞吐量與快取', ['traffic','throughput','cache']),
                ('指令與 sectors', ['instructions','sectors'])]
    for title,names in sections:
        cards+=f'<details><summary>{title}</summary>'+''.join(map(card,names))+'</details>'
    links=' · '.join(f'<a href="../summary/{s}.csv">{s}</a>' for s in ['latency','contrasts','geomeans','baselines','profiling','verification'])
    (out/'index.html').write_text(f'''<!doctype html><html lang="zh-Hant"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>V4 · Residual RMSNorm</title>
<style>body{{margin:3rem auto;max-width:980px;background:#eff4f7;color:#172d40;font:16px/1.6 system-ui;padding:0 1rem}}
img{{width:100%;display:block;margin:1rem 0;border-radius:10px}}a{{color:#126590}}h1{{line-height:1.2}}
table{{width:100%;background:white;border-collapse:collapse;font-variant-numeric:tabular-nums}}
td,th{{text-align:right;border-bottom:1px solid #dce4ea;padding:.4rem .8rem;white-space:nowrap}}
td:first-child,th:first-child{{text-align:left}}th{{background:#172d40;color:white}}
div{{overflow:auto;border-radius:.6rem}}summary{{cursor:pointer;padding:.8rem 0;font-weight:600}}
details{{border-bottom:1px solid #c9d6dd}}</style>
<h1>V4 · Residual RMSNorm</h1><p>GTX 1660 SUPER　/　FP32　/　256 threads per block</p>
<p>表格列出各尺寸 speedup 的幾何平均，超過 1× 代表加速。大型組為 N ≥ 512 且 H ≥ 4096。點選比較項目可開啟各尺寸的 heatmap。</p>
<div><table><thead><tr><th>比較項目</th><th>全部 42 組</th><th>大型 6 組</th>
<th>快 / 慢 / 未定（全部）</th></tr></thead><tbody>{table}</tbody></table></div>
<p>Retention 比較同一種存取方式下保留與重算 Z 的差異。128-bit 存取比較同一種四元素分組下的 float4 與 packed scalar。H ≤ 256 時 striped 只有一輪，無法觀察 unrolling 效益。</p>
<p>GPU event 時間取九輪中位數，每輪取七個 trial 平均時間的中位數。比值超過 1.03 且配對 Q1 &gt; 1 才標為快，低於 1/1.03 且配對 Q3 &lt; 1 才標為慢。此為描述性篩選。</p>
<h2>各尺寸與硬體計數器</h2>
<p>S 為跨步 scalar，P 為連續四元素 scalar，F 為 float4。R 代表重算，K 代表保留 Z。硬體計數器來自獨立 Nsight Compute 擷取。點選圖表可開啟原始 SVG。</p>
{cards}<h2>CSV</h2><p>{links}</p></html>''')
    print(f'{len(charts)} SVG charts and {out}/index.html')


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
