"""Check the released data, likelihood calculation and regenerated simulations."""
import numpy as np
from common import *

def main():
    a=load();models=fits();z=a['states'];ok=correct_mask(a)
    assert z.shape==(188,100,2) and int(ok.sum())==149
    assert np.bincount(a['choice'])[1:].tolist()==[89,99]
    assert np.max(np.abs(z[:,a['time']<0].mean(1)))<1e-5
    for c in [1,2]:
        for j,d in enumerate(DURATIONS):
            ids=(a['choice']==c)&np.isclose(a['duration'],d)
            mean=z[ids].mean(0)
            np.testing.assert_allclose(mean,a['cell_means'][(c-1)*8+j],atol=1e-12)
            np.testing.assert_allclose(mean[interval_mask(a,d)][-1],a['endpoints'][(c-1)*8+j],atol=1e-12)
    rows=evaluate(a,models)
    np.testing.assert_allclose([r['delta_bic'] for r in rows],[0,447.4256610758919,89.74080147917559],atol=1e-8)
    assert all(r['scalar_observations']==18044 for r in rows)
    assert [r['bic_k'] for r in rows]==[7,9,11]
    expected_rmse={'Linear':(55.76,54.49),'Auto-Bistable':(64.71,64.87),'Driven-Bistable':(56.19,54.92)}
    totals={};report={'BIC':rows,'simulation':{}}
    for name in NAMES:
        pt=roots(name,models[name]['model'])
        np.testing.assert_allclose(predict(name,models[name]['model'],pt),pt,atol=1e-7)
        path=ROOT/'outputs'/(name+'.npz')
        assert path.exists(),'Run python simulate.py first.'
        sim=np.load(path);mask=np.isfinite(sim['short_mean']).all(2)
        rmses=[float(np.sqrt(np.mean((sim['short_mean'][mask]-z[mask])**2))),
               float(np.sqrt(np.mean((sim['short_mean'][ok][mask[ok]]-z[ok][mask[ok]])**2)))]
        np.testing.assert_allclose(rmses,expected_rmse[name],atol=.0051,rtol=0)
        report['simulation'][name]={'RMSE_all_correct':rmses}
        if name!='Linear':
            stable=pt[[0,2]];radius=.1*np.linalg.norm(stable[1]-stable[0])
            terminal=sim['terminal_average'];assert np.isfinite(terminal).all()
            reached=np.linalg.norm(terminal[:,:,None,:]-stable[None,None,:,:],axis=3).min(2)<=radius
            totals[name]=[int(reached.sum()),int(reached[ok].sum())]
            report['simulation'][name]['reached_all_correct']=totals[name]
    assert totals=={'Auto-Bistable':[147,114],'Driven-Bistable':[172,134]},totals
    save_json(ROOT/'outputs/verification.json',report)
    print('Verified 188 trajectories, 16 groups, BIC, fixed points, RMSEs and terminal counts.')

if __name__=='__main__':main()
