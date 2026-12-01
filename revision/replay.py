"""Replay the reported stress differences from the frozen verification records."""
from hashlib import file_digest
from pathlib import Path
from statistics import median
import csv
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
LOADS={key:np.array([[1.,a],[1.,b]]) for key,a,b in [('light',0,.5),('nominal',.55,1.),('high',.90,1.30)]}

def read(p):
    return json.loads((ROOT/p).read_text(encoding='utf-8'))

def digest(p):
    with (ROOT/p).open('rb') as f:
        return file_digest(f,'sha256').hexdigest()

def close(a,b,atol=3.e-9):
    assert abs(a-b)<=atol,(a,b)

def hatch():
    protocol=read('hatch/protocol.json')
    report=read('hatch/verified_comparisons.json')
    assert report['protocol_sha256']==digest('hatch/protocol.json')
    flags=[]
    for pair,reference in zip(protocol['pairs'],report['pairs'],strict=True):
        stress=[]
        for record,method in zip(pair['shapes'],('neural','full_regional_kernel'),strict=True):
            name=record['name']
            g=f'hatch/geometry/{name}.npz'
            assert digest(g)==record['probe_sha256']
            with np.load(ROOT/g) as f:
                x,xy,regular=f['x'],f['stations'],f['regular']
            assert len(xy)==6271 and regular.sum()==659
            load=LOADS[pair['task'].split('_')[0]]
            result={}
            for h in protocol['iga_nominal_mm']:
                with np.load(ROOT/f'hatch/iga/{name}_h{h}.npz') as f:
                    field=f['signed']
                    np.testing.assert_array_equal(f['x'],x)
                    assert f['equilibrium']<3.e-6 and f['residual']<1.e-8
                    if h==10:
                        native=np.c_[field[:,regular],f['native_extra']]
                        close(np.abs(load@native).max(),record['prior_native_10_mpa'],atol=2.e-6)
                    result[f'iga_{h}']=np.abs(load@field).max()
            for h in protocol['abaqus_global_nominal_mm']:
                f=read(f'hatch/abaqus/{name}_h{h}.result.json')
                np.testing.assert_array_equal(f['x'],x)
                assert max(f['reaction_errors'].values())<2.e-6 and f['probe_projection_max_mm']<.003
                field=np.asarray(f['unit_load_stress'])
                assert field.shape==(2,len(xy))
                result[f'abaqus_{h}']=np.abs(load@field).max()
            for key,value in result.items():
                close(value,reference[method][key]['peak_mpa'])
            stress.append(result)
        delta={key:stress[0][key]-stress[1][key] for key in stress[0]}
        for key,value in delta.items():
            close(value,reference['common_dense_delta_mpa'][key])
        flags.append(delta['iga_6']<0 and delta['abaqus_6']<0)
        print(pair['label'], 'IGA 6',round(delta['iga_6'],6),'Abaqus 6',round(delta['abaqus_6'],6))
    assert sum(flags)==3

def bracket():
    plan=read('bracket/protocol.json')
    frozen=read('bracket/frozen_decisions.json')
    report=read('bracket/verified_comparison.json')['comparison']
    assert [digest('bracket/archived_contour_exclusions.npz')]==plan['data_sha256']['extra_exclusion_sha256']
    outcomes={7:[],8:[]}
    result={}
    for seed in plan['seed_order']:
        p=f'bracket/{seed}'
        assert digest(f'{p}/search.json')==frozen[str(seed)]
        targets={}
        for task in read(f'{p}/search.json')['tasks']:
            assert [m['method'] for m in task['methods']]==plan['method_order']
            for m in task['methods']:
                assert m['reference_accepted'] and ''.join(e['level'] for e in m['events'])==plan['solve_order']
                targets[task['name'],m['method']]=m['delivered']
        with (ROOT/p/'independent.csv').open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                key=row['task'],row['method']
                assert int(row['seed'])==seed and float(row['relative_equilibrium_error'])<3.e-6
                close(float(row['geometry_ratio']),.95,atol=2.e-12)
                actual=np.fromstring(row['normalized'].strip('()'),sep=',')
                np.testing.assert_allclose(actual,targets[key]['shape']['normalized'],rtol=0,atol=2.e-12)
                result[seed,row['task'],int(float(row['grid_mm'])),row['method']]=float(row['peak_mpa'])
    assert len(result)==32
    for pair in report['paired_results']:
        for h in (8,7):
            key=pair['seed'],pair['task'],h
            v=[result[key+(m,)] for m in plan['method_order']]
            delta=v[0]-v[1]
            close(delta,pair[f'candidate_minus_control_{h}mm_MPa'])
            outcomes[h].append(delta)
    t=1.e-8
    counts=(sum(v<-t for v in outcomes[7]),sum(v>t for v in outcomes[7]),sum(abs(v)<=t for v in outcomes[7]))
    assert counts==(2,3,3) and median(outcomes[7])==0.
    assert not any(x<=-1 and y<=-1 for x,y in zip(outcomes[7],outcomes[8],strict=True))
    print('7 mm lower, higher, tied',counts,'median',median(outcomes[7]))

if __name__=='__main__':
    hatch()
    bracket()
    print('40 hatch shape/grid readouts and 32 fixed-mass check records verified.')

