#!/usr/bin/env python3
"""Independently reconcile exported arrays, metrics, and executed notebook.

No simulations or model fitting are performed. This is an artifact consistency
check, complementing the simulator regression tests in tests/test_core.py.
"""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
checks = []

def check(condition, label):
    if not condition:
        raise AssertionError(label)
    checks.append(label)

def close(actual, expected, label):
    check(math.isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-12), label)

def unique_failures(bits, failures):
    _, first = np.unique(bits, axis=0, return_index=True)
    keep = np.zeros(len(bits), dtype=bool)
    keep[first] = True
    return keep & failures

def main():
    m = json.loads((ROOT/'results/metrics.json').read_text())
    a = np.load(ROOT/'results/run_data.npz', allow_pickle=False)
    receipt = json.loads((ROOT/'results/run_receipt.json').read_text())
    d, h = m['dataset'], m['hunt']
    names = ['geofence','energy','time']
    cfg = m['config']['simulator']
    check(m['schema_version'] == 2, 'metrics schema version 2')
    check(a['dataset_X'].shape == (20000,9), 'dataset dimensions')
    check(np.array_equal(a['dataset_y'], a['dataset_fail'].astype(int)), 'labels equal simulator failures')
    expected_flags = np.column_stack((a['dataset_max_xte'] > cfg['geofence'],
                                     a['dataset_reserve'] < cfg['reserve'],
                                     a['dataset_time'] > cfg['time_limit']))
    check(np.array_equal(expected_flags, a['dataset_violations']), 'independent flags equal reported outcomes and thresholds')
    check(np.array_equal(expected_flags.any(axis=1), a['dataset_fail']), 'failure is OR of requirements')
    check(int(a['dataset_y'].sum()) == d['failures'], 'dataset failure count')
    close(a['dataset_y'].mean(), d['failure_rate'], 'dataset failure rate')
    check(sum(d['violation_signatures'].values()) == d['failures'], 'dataset signature union')
    check(int((expected_flags.sum(axis=1)>1).sum()) == d['multi_requirement_failures'], 'dataset overlap count')
    for j,name in enumerate(names):
        check(int(expected_flags[:,j].sum()) == d['by_requirement'][name], 'dataset '+name+' count')
    partitions = [a[k+'_indices'] for k in ['train','valid','test']]
    check(len(set(np.concatenate(partitions).tolist())) == 20000, 'split union covers dataset without overlap')
    check(sum(map(len,partitions)) == 20000, 'split total')
    for name,indices in zip(['train','valid','test'],partitions):
        check(len(indices)==d[name], name+' split size')
        check(int(a['dataset_y'][indices].sum()) == d['split_failures'][name], name+' positive count')
    check(np.array_equal(a['dataset_y'][a['test_indices']], a['test_y']), 'test archive labels use held-out indices')
    for slug, row in [('logistic',m['models']['logistic_regression']['test']),('mlp',m['models']['mlp_test'])]:
        probability = a['test_probability_'+slug]
        predicted = probability >= m['config']['model']['decision_threshold']
        independent = dict(precision=precision_score(a['test_y'],predicted,zero_division=0),
            recall=recall_score(a['test_y'],predicted,zero_division=0),
            f1=f1_score(a['test_y'],predicted,zero_division=0),
            roc_auc=roc_auc_score(a['test_y'],probability),
            average_precision=average_precision_score(a['test_y'],probability))
        for key,value in independent.items(): close(row[key],value,slug+' test '+key)
    check(np.array_equal(confusion_matrix(a['test_y'],a['test_probability_mlp']>=.5,labels=[0,1]),m['models']['mlp_confusion_matrix']), 'MLP confusion matrix')
    best = max(m['models']['mlp_search'],key=lambda row:row['average_precision'])
    check(best==m['models']['mlp_selected'],'MLP chosen by external validation AP')
    low = np.array([row['low'] for row in m['config']['parameters']])
    high = np.array([row['high'] for row in m['config']['parameters']])
    base_widths = np.array(m['config']['diversity']['base_widths'])
    main_worst = []
    for method,slug in [('Random search','random'),('GA on the simulator','ga_sim'),('GA on the neural network','ga_model')]:
        summary = h[method]
        recomputed_found = []
        pooled_flags = np.zeros(3,dtype=int)
        for i,seed in enumerate(h['seeds']):
            prefix=f'{slug}_seed{seed}_'
            bits, x, fail = a[prefix+'bits'],a[prefix+'X'],a[prefix+'fail']
            check(len(x)==1000 and len(fail)==1000, f'{slug}/{seed} 1000 archived simulator outcomes')
            check(summary['simulator_evaluations_per_run'][i]==1000, f'{slug}/{seed} measured budget')
            check(summary['surrogate_evaluations_per_run'][i]==(6000 if slug=='ga_model' else 0), f'{slug}/{seed} model count')
            decoded = low + (bits.reshape(len(bits),9,12) @ (2**np.arange(11,-1,-1))) / 4096 * (high-low)
            check(np.array_equal(x,decoded),f'{slug}/{seed} archived bit decoding')
            check(np.all((x>=low)&(x<high)),f'{slug}/{seed} parameter bounds')
            flags=a[prefix+'violations']
            check(np.array_equal(flags.any(axis=1),fail),f'{slug}/{seed} union of flags')
            keep=unique_failures(bits,fail)
            found=int(keep.sum()); recomputed_found.append(found)
            check(found==summary['found_per_run'][i],f'{slug}/{seed} unique failing-input count')
            check(int(fail.sum())==summary['raw_failures_per_run'][i],f'{slug}/{seed} raw failure count')
            check(np.array_equal(np.cumsum(keep),a[prefix+'curve']),f'{slug}/{seed} cumulative curve')
            close(((x[keep]-low)/(high-low)).std(axis=0).mean(),summary['spread_per_run'][i],f'{slug}/{seed} within-run spread')
            pooled_flags += flags[keep].sum(axis=0)
            outcomes=np.column_stack([a[prefix+k][keep] for k in ['max_xte','reserve','time','hold_time']])
            for bin_name,scale in [('half',.5),('base',1),('double',2)]:
                keys=np.column_stack((flags[keep],np.floor(outcomes/(base_widths*scale)).astype(np.int64)))
                count=len(np.unique(keys,axis=0))
                check(count==summary['behavior_bins'][bin_name]['counts_per_run'][i],f'{slug}/{seed} {bin_name} outcome bins')
            if slug=='ga_sim':
                index=int(np.argmin(a[prefix+'margin']))
                main_worst.append((float(a[prefix+'margin'][index]),seed,index,x[index],prefix))
        check(pooled_flags.tolist()==[summary['by_requirement'][k] for k in names],slug+' pooled independent counts')
        close(np.mean(recomputed_found),summary['mean'],slug+' mean yield')
        close(np.std(recomputed_found),summary['std'],slug+' population SD')
        close(np.mean(summary['spread_per_run']),summary['spread'],slug+' mean within-run spread')
        for bin_name in ['half','base','double']:
            close(np.mean(summary['behavior_bins'][bin_name]['counts_per_run']),summary['behavior_bins'][bin_name]['mean'],slug+' '+bin_name+' bin mean')
    worst=min(main_worst,key=lambda row:row[0])
    w=m['worst_scenario']
    close(worst[0],w['margin'],'worst margin over all five main direct-GA runs')
    check((worst[1],worst[2])==(w['seed'],w['evaluation_index']),'worst seed and archive index')
    check(np.array_equal(worst[3],np.array([w[row['name']] for row in m['config']['parameters']])),'worst scenario parameters')
    for key in ['max_xte','reserve','time','hold_time']:
        close(w[key],a[worst[4]+key][worst[2]],'worst '+key)
    for row in m['ga_search']:
        count=[]
        for seed in h['seeds']:
            prefix=(f'ga_sim_seed{seed}_' if row['reused_main_runs'] else
                f"grid_p{row['population']}_g{row['generations']}_m{str(row['mutation_scale']).replace('.', 'p')}_seed{seed}_")
            check(len(a[prefix+'fail'])==1000, prefix+'1000 outcomes')
            count.append(int(unique_failures(a[prefix+'bits'],a[prefix+'fail']).sum()))
        check(count==row['found_per_run'],f"GA grid {row['population']}/{row['mutation_scale']} unique failures")
        close(np.mean(count),row['mean'],f"GA grid {row['population']}/{row['mutation_scale']} mean")
    ledger=m['accounting']['phases']
    expected={'offline_dataset':20000,'main_random':5000,'main_ga_sim':5000,'main_ga_model':5000,
              'ga_grid_additional':40000,'visualization':3,'live_scenario_demo':1,'live_search_demo':2000}
    check({k:v['scenario_evaluations'] for k,v in ledger.items()}==expected,'measured phase ledger')
    check(sum(expected.values())==m['accounting']['total_simulator_evaluations'],'complete scenario ledger total')
    core=(ROOT/'failure_hunter_core.py').read_text()
    core_hash=hashlib.sha256(core.encode()).hexdigest()
    check(core_hash==m['verification']['core_sha256']==receipt['core_sha256'],'core provenance hash')
    nb=json.loads((ROOT/'failure_hunter.ipynb').read_text())
    code=[c for c in nb['cells'] if c['cell_type']=='code']
    sources=[''.join(c['source']) for c in code]
    check(core.strip() in sources,'standalone notebook embeds current core')
    check([c['execution_count'] for c in code]==list(range(1,len(code)+1)),'all code cells executed in order')
    check(not any(o.get('output_type')=='error' for c in code for o in c.get('outputs',[])),'no saved notebook cell errors')
    check(any('image/png' in o.get('data',{}) for c in code for o in c.get('outputs',[])),'saved rich figure outputs')
    check(hashlib.sha256('\n'.join(sources).encode()).hexdigest()==nb['metadata']['failure_hunter']['code_sha256'],'notebook code provenance hash')
    for filename,digest in receipt['result_sha256'].items():
        check(hashlib.sha256((ROOT/'results'/filename).read_bytes()).hexdigest()==digest,filename+' receipt hash')
    report={'status':'passed','checks_passed':len(checks),'simulations_run_by_this_check':0,'checks':checks}
    (ROOT/'results/artifact_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'PASS: {len(checks)} exported-array, metric and notebook consistency checks; no simulations rerun.')

if __name__=='__main__':
    main()
