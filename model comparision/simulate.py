"""Recompute both figures' stochastic summaries without retaining all paths.

Short simulations: seed 20260812, trial-major noise, 100 runs/start.
Extended simulations: seed 20260921, time-major noise, 600 stored states.
The supplementary short curves are prefixes of the extended simulations.
Only summaries, displayed paths and final-20-state averages are saved.
"""
import argparse
from pathlib import Path
import numpy as np
from common import *

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',type=Path)
    p.add_argument('--output',type=Path,default=ROOT/'outputs')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    a=load();models=fits(args.models);z=a['states'];n=len(z)
    bound=1000*max(float(np.quantile(np.abs(z),.999)),1.)
    short={name:np.full_like(z,np.nan) for name in NAMES}
    examples={name:np.full((n,2,len(a['time']),2),np.nan) for name in NAMES}
    rng=np.random.default_rng(20260812)
    for i,d in enumerate(a['duration']):
        tm=interval_mask(a,d);obs=z[i,tm];noise=rng.normal(size=(100,len(obs)-1,2))
        for name in NAMES:
            paths=np.full((100,len(obs),2),np.nan);paths[:,0]=obs[0]
            sigma=np.sqrt(models[name]['metrics']['innovation_variance'])
            for step in range(1,len(obs)):
                ids=np.flatnonzero(np.isfinite(paths[:,step-1]).all(1))
                with np.errstate(over='ignore',invalid='ignore'):
                    nxt=predict(name,models[name]['model'],paths[ids,step-1])+sigma*noise[ids,step-1]
                good=np.isfinite(nxt).all(1)&(np.max(np.abs(nxt),axis=1)<=bound)
                paths[ids[good],step]=nxt[good]
            short[name][i,tm]=np.nanmean(paths,axis=0)
            examples[name][i][:,tm]=paths[:2]
    i0=int(np.flatnonzero(a['time']>=0)[0]);starts=z[:,i0]
    for name in NAMES:
        print('Simulating',name,flush=True)
        current=np.repeat(starts[:,None,:],100,axis=1)
        # Retain the first 48 states for own-duration figures, not all 600.
        means=np.full((n,48,2),np.nan);sample=np.full_like(means,np.nan)
        means[:,0]=starts;sample[:,0]=starts
        last=np.full((20,n,100,2),np.nan);rng=np.random.default_rng(20260921)
        sigma=np.sqrt(models[name]['metrics']['innovation_variance'])
        for step in range(1,600):
            noise=rng.normal(size=(n,100,2))
            flat=current.reshape(-1,2);ids=np.flatnonzero(np.isfinite(flat).all(1))
            nxt=np.full_like(flat,np.nan)
            with np.errstate(over='ignore',invalid='ignore'):
                pred=predict(name,models[name]['model'],flat[ids])+sigma*noise.reshape(-1,2)[ids]
            good=np.isfinite(pred).all(1)&(np.max(np.abs(pred),axis=1)<=bound)
            nxt[ids[good]]=pred[good];current=nxt.reshape(n,100,2)
            if step<48:
                count=np.isfinite(current).all(2).sum(1)
                np.divide(np.nansum(current,axis=1),count[:,None],out=means[:,step],where=count[:,None]>0)
                sample[:,step]=current[:,0]
            last[step%20]=current
        terminal=last.mean(0)
        np.savez_compressed(args.output/(name+'.npz'),short_mean=short[name],short_samples=examples[name],
                            extended_mean=means,extended_sample=sample,terminal_average=terminal)
    save_json(args.output/'comparison.json',evaluate(a,models))
    save_json(args.output/'simulation_settings.json',dict(short_seed=20260812,extended_seed=20260921,
        realizations_per_start=100,stored_states=600,dt_s=.05,terminal_average_states=20,
        radius_fraction=.1,divergence_bound=bound,model_file_sha256=__import__('hashlib').sha256(
            Path(args.models or ROOT/'data/fitted_models.json').read_bytes()).hexdigest()))

if __name__=='__main__':main()
