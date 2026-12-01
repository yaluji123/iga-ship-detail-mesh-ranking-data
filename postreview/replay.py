from collections import defaultdict
import csv
import json
from pathlib import Path
from hashlib import file_digest

import numpy as np

WORK=Path(__file__).resolve().parent
ROOT=WORK
REPLAY=WORK.parent/'revision'
LOADS={key:np.array([[1.,a],[1.,b]]) for key,a,b in [('light',0,.5),('nominal',.55,1.),('high',.90,1.30)]}

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def sha(p):
    with p.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()

line=ROOT/'pairwise_rank_reversals.csv'
with line.open(encoding='utf-8-sig',newline='') as f:
    reversal=list(csv.DictReader(f))
pool={}
flips={}
for h in [72,18,8]:
    rows=[r for r in reversal if int(r['source_grid_mm'])==h]
    assert len(rows)==80
    flips[h]=dict(n=len(rows),native=sum(int(r['native_reversal']) for r in rows),
             common=sum(int(r['common_probe_reversal']) for r in rows),
             both=sum(int(r['native_reversal'])*int(r['common_probe_reversal']) for r in rows))
    pool[h]={}
    for mode in ['native','common']:
        cases=defaultdict(dict)
        for r in rows:
            g=cases[r['pool'],r['hydrostatic_coefficient'],r['equipment_coefficient']]
            for token in 'ab':
                i=r['candidate_'+token]
                pair=tuple(float(r[f'{mode}_{token}_{grid}_mpa']) for grid in ('source','target'))
                if i in g:
                    np.testing.assert_array_equal(g[i],pair)
                g[i]=pair
        assert len(cases)==8 and all(len(g)==5 for g in cases.values())
        matches=[]
        for k,g in sorted(cases.items()):
            chosen=min(g,key=lambda i:g[i][0])
            target=min(g,key=lambda i:g[i][1])
            hits=g[chosen][1]-g[target][1]
            matches.append(dict(pool=k[0],loads=list(map(float,k[1:])),chosen=chosen,
                                reference_best=target,excess_at_7_MPa=hits))
        pool[h][mode]=dict(agree=sum(r['excess_at_7_MPa']<1e-8 for r in matches),n=8,
                           maximum_excess_MPa=max(r['excess_at_7_MPa'] for r in matches),cases=matches)

hatch=read(REPLAY/'hatch/verified_comparisons.json')
fixed=[]
bias=[]
for pair in hatch['pairs']:
    result={}
    for arm in pair['shapes']:
        name=arm['name']
        with np.load(REPLAY/'hatch/geometry'/f'{name}.npz',allow_pickle=False) as bank:
            xy=bank['stations'][:,:2]
        # Both thickness steps are located at fixed global x=600 or y=300.
        off=np.abs(xy-[600,300])
        axis_ok=(off>=1-1e-9) | np.isclose(off[...,None],[.05,.15,.5],rtol=0,atol=1e-8).any(axis=-1)
        mask=np.all(axis_ok,axis=1)
        load=LOADS[pair['task'].split('_')[0]]
        peak={}
        native={}
        for typ,levels in [('iga',[10,8,6]),('abaqus',[9,6])]:
            for h in levels:
                if typ=='iga':
                    with np.load(REPLAY/'hatch/iga'/f'{name}_h{h}.npz',allow_pickle=False) as f:
                        field=f['signed']
                else:
                    field=np.asarray(read(REPLAY/'hatch/abaqus'/f'{name}_h{h}.result.json')['unit_load_stress'])
                value=np.abs(load @ field)
                dof=f'{typ}_{h}'
                native[dof]=float(value.max())
                peak[dof]=float(value[:,mask].max())
        bias.append(native['iga_6']-native['abaqus_6'])
        result[arm['method']]=peak
    fixed.append(dict(label=pair['label'],delta_MPa={k:result['n'][k]-result['k'][k] for k in result['n']}))
equal=ROOT/'equal_mass_summary.json'
diagnostic=read(equal)
assert diagnostic['pool_size']==9
small=dict(sources={'bracket_pairwise_csv':sha(line),'equal_mass_frozen_summary':sha(equal),
                    'replayed_hatch_summary':sha(REPLAY/'hatch/verified_comparisons.json')},
           bracket_pairwise=flips, bracket_top_choice=pool, hatch_fixed_offsets=fixed,
           hatch_finest_absolute_gap_MPa=[min(bias),max(bias)],
           equal_mass_screen={g:{k:v['screening_regret_mpa'] for k,v in group.items()}
                              for g,group in diagnostic['grid_comparisons'].items()})
assert [pool[g]['native']['agree'] for g in (72,18,8)]==[3,6,8]
assert flips[72]==dict(n=80,native=26,common=26,both=23)
(WORK/'postreview_checks.json').write_text(json.dumps(small,indent=2,allow_nan=False)+'\n',encoding='utf-8')
print('native and common top choice',[(g,{k:(v['agree'],round(v['maximum_excess_MPa'],4)) for k,v in x.items()}) for g,x in pool.items()])
print('fixed hatch',fixed,'absolute gap',min(bias),max(bias))
print(small['equal_mass_screen'])

