"""Export panel-level source data as CSV and structured JSON for Excel.

Run simulate.py first. All coordinates are unsmoothed. The generated JSON
describes side-by-side tables matching the supplied source-data template.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from common import *

def table(title,headers,rows):
    return dict(title=title,headers=headers,rows=rows)

def trajectory_table(a,ids):
    rows=[]
    for i in ids:
        mask=interval_mask(a,a['duration'][i])
        for step,(time,point) in enumerate(zip(a['time'][mask],a['states'][i,mask])):
            rows.append([int(i),float(a['duration'][i]),int(a['choice'][i]),step,float(time),*point])
    return table('Pseudotrial trajectories',['Pseudotrial ID','Duration (s)','Choice (1=short, 2=long)','Step','Time from first cue (s)','Global PC1','Global PC2'],rows)

def group_table(a,groups,kind='observed',array=None,extended=False):
    rows=[]
    for choice,d,ids in groups:
        mask=interval_mask(a,d);times=a['time'][mask]
        curve=a['states'][ids].mean(0)[mask] if array is None else (array[ids,:len(times)].mean(0) if extended else array[ids].mean(0)[mask])
        for step,(t,point) in enumerate(zip(times,curve)):
            rows.append([d,choice,len(ids),step,float(t),*point])
    return table(kind,['Duration (s)','Choice (1=short, 2=long)','Pseudotrials','Step','Time from first cue (s)','Global PC1','Global PC2'],rows)

def root_table(name,model):
    pts=roots(name,model)
    return table('Fixed points at interval input q=1',['Global PC1','Global PC2','Label'],
                 [[*p,label] for p,label in zip(pts,['Linear'] if name=='Linear' else ['L','S','R'])])

def schematic(name):
    if name=='Linear':
        x=np.linspace(-2.4,2.4,23);y=np.linspace(-2,2,21);A=np.array([[.86,-.08],[.05,.78]]);b=np.array([.25,.05])
        xx,yy=np.meshgrid(x,y);p=np.c_[xx.ravel(),yy.ravel()];delta=p@(A-np.eye(2)).T+b
        points=[[*np.linalg.solve(np.eye(2)-A,b),'Linear']]
    else:
        x=np.linspace(-2.2,2.2,27);y=np.linspace(-1.8,1.8,25)
        xx,yy=np.meshgrid(x,y);p=np.c_[xx.ravel(),yy.ravel()]
        delta=np.c_[-.72*(p[:,0]+1)*p[:,0]*(p[:,0]-1),-.62*(p[:,1]-.35*p[:,0])]
        points=[[-1,-.35,'L'],[0,0,'S'],[1,.35,'R']]
    scaled=delta/np.percentile(np.linalg.norm(delta,axis=1),90)
    return [table('Illustrative vector field (not fitted data)', ['Z1','Z2','dZ1','dZ2','Normalized dZ1','Normalized dZ2'],np.c_[p,delta,scaled].tolist()),
            table('Illustrative fixed points',['Z1','Z2','Label'],points)]

def terminal_tables(a,models,arrays,ids,by_choice):
    raw=[];rates=[];i0=int(np.flatnonzero(a['time']>=0)[0])
    for name in NAMES[1:]:
        stable=roots(name,models[name]['model'])[[0,2]];span=np.linalg.norm(stable[1]-stable[0])
        terminal=arrays[name]['terminal_average']
        for i in ids:
            for run,p in enumerate(terminal[i]):
                distance=np.linalg.norm(p[None,:]-stable,axis=1)/span
                near=np.flatnonzero(distance<=.1)
                label='neither' if not len(near) else ('L' if near[0]==0 else 'R')
                raw.append([name,float(a['duration'][i]),int(a['choice'][i]),int(i),run,*a['states'][i,i0],*p,*distance,label,.1])
        for choice in ([1,2] if by_choice else [0]):
            for d in DURATIONS:
                selected=ids[np.isclose(a['duration'][ids],d)&((a['choice'][ids]==choice) if choice else True)]
                pts=terminal[selected]
                dist=np.linalg.norm(pts[:,:,None,:]-stable[None,None,:,:],axis=3).min(2)
                count=int((dist<=.1*span).sum());total=100*len(selected)
                rates.append([name,float(d),choice,len(selected),total,count,count/total])
    return [table('Final 20-state averages (600 stored states)',
        ['Model','Duration (s)','Choice (1=short, 2=long)','Pseudotrial ID','Realization (0-based)',
         'Start PC1','Start PC2','Final mean PC1','Final mean PC2','Distance to L / root separation',
         'Distance to R / root separation','Terminal class','Radius / root separation'],raw),
        table('Terminal-state reaching', ['Model','Duration (s)','Choice (0=pooled)','Starts','Realizations','Reached','Reaching fraction'],rates)]

def rollout_tables(a,models,arrays,name,groups,all_choice):
    blocks=[group_table(a,groups)]
    rows=[];selected=selected_correct(a)
    for choice,d,ids in groups:
        times=a['time'][interval_mask(a,d)]
        ids_show=ids[:1] if all_choice else selected[np.isclose(a['duration'][selected],d)]
        for i in ids_show:
            for run in ([0] if all_choice else [0,1]):
                path=(arrays[name]['extended_sample'][i,:len(times)] if all_choice else arrays[name]['short_samples'][i,run,interval_mask(a,d)])
                for step,(t,pt) in enumerate(zip(times,path)):
                    rows.append([int(i),float(d),choice,run,step,float(t),*pt])
    blocks.append(table('Displayed stochastic trajectories',['Pseudotrial ID','Duration (s)','Choice (1=short, 2=long)','Realization (0-based)','Step','Time from first cue (s)','Global PC1','Global PC2'],rows))
    blocks.append(group_table(a,groups,'Model mean trajectories',arrays[name]['extended_mean' if all_choice else 'short_mean'],extended=all_choice))
    blocks.append(root_table(name,models[name]['model']))
    return blocks

def export(output,filename,sheets):
    output.mkdir(parents=True,exist_ok=True)
    save_json(output/(filename+'.json'),sheets)
    csvdir=output/filename;csvdir.mkdir(exist_ok=True)
    for sheet in sheets:
        for j,block in enumerate(sheet['blocks']):
            with (csvdir/(sheet['name'].replace(' ','_')+f'_{j+1}.csv')).open('w',newline='',encoding='utf-8') as f:
                wr=csv.writer(f);wr.writerow(block['headers']);wr.writerows(block['rows'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=ROOT/'outputs')
    p.add_argument('--models',type=Path);args=p.parse_args()
    a=load();models=fits(args.models);arrays={n:dict(np.load(args.input/(n+'.npz'))) for n in NAMES}
    correct=np.flatnonzero(correct_mask(a));all_ids=np.arange(len(a['states']))
    groups=[(1 if d<1.5 else 2,float(d),correct[np.isclose(a['duration'][correct],d)]) for d in DURATIONS]
    allgroups=[(c,float(d),all_ids[(a['choice']==c)&np.isclose(a['duration'],d)]) for c in [1,2] for d in DURATIONS]
    notes=[['Version','Current unsmoothed figures; descriptive model names; corrected independent parameter counts.'],
        ['Figure mapping','Extended Data Fig. 4 = Response Fig. 17. Supplementary Response Fig. 1 is separate.'],
        ['Population','176 neurons, 16 sessions, 188 pseudotrials (149 correct, 39 error).'],
        ['Fitting','One parameter set per model, fitted to all correct and error pseudotrials.'],
        ['Data scope','Baseline-subtracted global PC1-PC2 coordinates; processed data, not spike recordings.'],
        ['Time','50-ms bins; time is bin center relative to first cue. First interval bin center is 0.025 s.'],
        ['IDs','Pseudotrial IDs are zero-based in the shared 188-pseudotrial array.'],
        ['Choices','1 = reported short; 2 = reported long. Correct display uses the physical category.'],
        ['Means','Arithmetic means of the displayed subset; no curve smoothing.'],
        ['Bistable models','Auto-Bistable = autonomous; Driven-Bistable = interval driven. L/R are geometric root labels.'],
        ['Parameter counts','Dynamics: 6, 8, 10. BIC, including one noise variance: 7, 9, 11.'],
        ['BIC observations','9,022 two-dimensional transitions = 18,044 scalar coordinate residuals.'],
        ['Simulation','100 stochastic realizations/start. Extended runs contain 600 stored states (29.95 s after start).'],
        ['Terminal reaching','Final-20-state mean within 0.1 times stable-root separation of either root. Reaching fraction is stored as a fraction, not percent.'],
        ['Random seeds','Main j-l: 20260812. Main i and supplementary e-h: 20260921.'],
        ['Provenance','Exported by source_data.py from pseudotrials.npz, fitted_models.json, and regenerated simulations.']]
    main=[dict(name='README',blocks=[table('Source data guide',['Item','Description'],notes)])]
    for panel,name in zip('abc',NAMES):main.append(dict(name='ED Fig 4'+panel,blocks=schematic(name)))
    main.append(dict(name='ED Fig 4d',blocks=[trajectory_table(a,correct),group_table(a,groups,'Mean trajectories')]))
    xx,yy=np.meshgrid(np.linspace(*XLIM,13),np.linspace(*YLIM,13));grid=np.c_[xx.ravel(),yy.ravel()]
    sx,sy=np.meshgrid(np.linspace(*XLIM,23),np.linspace(*YLIM,23));sg=np.c_[sx.ravel(),sy.ravel()]
    p90=np.quantile(np.concatenate([np.linalg.norm(predict(n,models[n]['model'],sg)-sg,axis=1) for n in NAMES]),.9)
    multiplier=1.45*min(np.ptp(XLIM),np.ptp(YLIM))/12/p90
    for panel,name in zip('efg',NAMES):
        model=models[name]['model'];delta=predict(name,model,grid)-grid;speed=np.linalg.norm(delta,axis=1)
        shown=delta*np.minimum(1,p90/np.maximum(speed,1e-12))[:,None]*multiplier
        blocks=[table('Vector field at interval input q=1',['Global PC1','Global PC2','dPC1 per 50 ms','dPC2 per 50 ms','Speed (PC units/step)','Display dPC1','Display dPC2'],np.c_[grid,delta,speed,shown].tolist()),group_table(a,groups,'Mean trajectories'),root_table(name,model)]
        if name!='Linear':
            center=np.array(model['center']);direction=np.array([-np.sin(model['phi']),np.cos(model['phi'])])
            blocks.append(table('Separatrix',['Anchor PC1','Anchor PC2','Direction PC1','Direction PC2'],[[*center,*direction]]))
        main.append(dict(name='ED Fig 4'+panel,blocks=blocks))
    stats=evaluate(a,models)
    main.append(dict(name='ED Fig 4h',blocks=[table('Model comparison',list(stats[0]),[list(row.values()) for row in stats])]))
    main.append(dict(name='ED Fig 4i',blocks=terminal_tables(a,models,arrays,correct,False)))
    for panel,name in zip('jkl',NAMES):main.append(dict(name='ED Fig 4'+panel,blocks=rollout_tables(a,models,arrays,name,groups,False)))
    # The supplementary figure uses all 16 duration-by-choice groups.
    supp=[dict(name='README',blocks=[table('Source data guide',['Item','Description'],notes)])]
    supp.append(dict(name='Supp Fig 1a',blocks=[trajectory_table(a,all_ids)]))
    supp.append(dict(name='Supp Fig 1b',blocks=[group_table(a,allgroups,'16 condition means')]))
    for panel,endpoint in [('c',False),('d',True)]:
        rows=[];meanrows=[]
        for i in all_ids:
            idx=np.flatnonzero(interval_mask(a,a['duration'][i]))[-1 if endpoint else 0]
            rows.append([int(i),float(a['duration'][i]),int(a['choice'][i]),float(a['time'][idx]),*a['states'][i,idx]])
        for c,d,ids in allgroups:
            idx=np.flatnonzero(interval_mask(a,d))[-1 if endpoint else 0]
            meanrows.append([d,c,len(ids),float(a['time'][idx]),*a['states'][ids,idx].mean(0)])
        supp.append(dict(name='Supp Fig 1'+panel,blocks=[table('Individual endpoints' if endpoint else 'Individual starts',
            ['Pseudotrial ID','Duration (s)','Choice (1=short, 2=long)','Time from first cue (s)','Global PC1','Global PC2'],rows),
            table('Condition-mean endpoints' if endpoint else 'Condition-mean starts',['Duration (s)','Choice (1=short, 2=long)','Pseudotrials','Time from first cue (s)','Global PC1','Global PC2'],meanrows)]))
    supp.append(dict(name='Supp Fig 1e',blocks=terminal_tables(a,models,arrays,all_ids,True)))
    for panel,name in zip('fgh',NAMES):supp.append(dict(name='Supp Fig 1'+panel,blocks=rollout_tables(a,models,arrays,name,allgroups,True)))
    export(args.input,'SourceData_ExtendedData_Fig4',main)
    export(args.input,'SourceData_Supplementary_Response_Fig1',supp)
    print('Exported 12 main panels and 8 supplementary panels, with guides.',flush=True)

if __name__=='__main__':main()
