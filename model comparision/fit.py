"""Optional all-condition refit using the original objective and constraints.

Default 1000 SLSQP iterations per start; initialization models are included.
Output is separate from the published fitted parameters.
"""
import argparse
from types import SimpleNamespace
from common import ROOT, load, save_json, evaluate
import numerics
import numpy as np
import json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--maxiter', type=int, default=1000)
    p.add_argument('--output', default=str(ROOT/'outputs/refitted_models.json'))
    args=p.parse_args(); a=load()
    init=json.loads((ROOT/'data/initialization.json').read_text())
    samples=numerics.collect_samples(a['states'],a['duration'],a['time'])
    axis=a['endpoints'][8:].mean(0)-a['endpoints'][:8].mean(0);axis/=np.linalg.norm(axis)
    model,metrics=numerics.fit_linear(samples)
    result={'Linear':dict(model=model,metrics=metrics)}
    for name,driven,k in [('Driven-Bistable',True,10),('Auto-Bistable',False,8)]:
        starts=[init[name]]
        if not driven:starts.append(result['Driven-Bistable']['model'])
        print('Fitting',name,flush=True)
        model,meta=numerics.fit_bistable(samples,starts,a['endpoints'],axis,init['thresholds'],
            SimpleNamespace(minimum_angle_deg=0.,maxiter=args.maxiter,max_starts=8),cue_driven=driven)
        metrics=numerics.fit_information_metrics(model,samples,k)
        result[name]=dict(model=model,metrics=metrics,optimizer=meta)
        print(name,'feasible=',meta['feasible'],'RSS=',metrics['field_rss'],flush=True)
    from pathlib import Path
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    save_json(args.output,result)
    save_json(Path(args.output).with_suffix('.comparison.json'),evaluate(a,result))

if __name__=='__main__':main()
