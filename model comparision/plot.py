"""Recreate the scientific panels from exported source-data tables.

Same data, panel order, colors and axis limits. PDF/SVG are editable vectors.
The publication Illustrator artwork has additional manual text/arrow placement;
this portable script reproduces the numerical panels, not Illustrator objects.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import *

PALETTE=np.array([[.224,.141,.286],[.259,.192,.471],[.208,.349,.525],[.145,.482,.533],
                  [.145,.600,.502],[.306,.706,.416],[.604,.784,.271],[.949,.871,.208]])
CHOICE={1:'#443983',2:'#21918c'}
ORANGE='#DB811C'

def colored(d,c,choice):return CHOICE[int(c)] if choice else PALETTE[np.argmin(abs(DURATIONS-d))]

def curves(ax,block,choice=False,gray=False,thin=False):
    h=block['headers'];r=block['rows'];di=h.index('Duration (s)');ci=h.index('Choice (1=short, 2=long)')
    if 'Pseudotrial ID' in h:
        keys=['Pseudotrial ID']+(['Realization (0-based)'] if 'Realization (0-based)' in h else [])
    else:keys=['Duration (s)','Choice (1=short, 2=long)']
    indices=[h.index(k) for k in keys];groups={}
    for row in r:groups.setdefault(tuple(row[i] for i in indices),[]).append(row)
    for rows in groups.values():
        pts=np.array([x[-2:] for x in rows]);col='.5' if gray else colored(rows[0][di],rows[0][ci],choice)
        ax.plot(*pts.T,color=col,lw=.45 if thin else 1.1,alpha=.18 if thin else .85)
        if not thin and not gray:
            ax.plot(*pts[0],'o',ms=3,mfc='white',mec=col,mew=.6)
            ax.plot(*pts[-1],'D',ms=3,mfc=col,mec='white',mew=.3)

def geometry(ax,name,model,guide=None):
    pt=roots(name,model)
    if name=='Linear':ax.scatter(*pt[0],c='#C54945',marker='P',s=38,zorder=8)
    else:
        ax.scatter(pt[[0,2],0],pt[[0,2],1],c='#32785d',s=24,edgecolor='white',lw=.5,zorder=8)
        ax.scatter(*pt[1],c='black',marker='D',s=23,edgecolor='white',lw=.5,zorder=8)
        direction=np.array([-np.sin(model['phi']),np.cos(model['phi'])])
        line=pt[1]+np.array([-1200,1200])[:,None]*direction
        ax.plot(*line.T,'--',color=ORANGE,lw=.8)
        for p,label,offset in [(pt[0],'L',(0,-10)),(pt[2],'R',(-8,7))]:
            ax.annotate(label,p,xytext=offset,textcoords='offset points',fontsize=7,color='#32785d')
        if guide is not None:
            p=np.asarray(guide);p=p-p.mean(0)+np.array([100.,165.])
            ax.annotate('',xy=p[1],xytext=p[0],arrowprops=dict(arrowstyle='<->',color='#733C92',lw=1.2))
            for point,label in zip(p,['Short','Long']):ax.annotate(label,point,xytext=(0,5),textcoords='offset points',ha='center',color='#733C92',fontsize=7)
    if name!='Auto-Bistable':
        v=np.asarray(model.get('cue_drive_world',model.get('b_tick')))/[np.ptp(XLIM),np.ptp(YLIM)]
        v*=.14/np.linalg.norm(v)
        ax.annotate('',xy=np.array([.12,.12])+v,xytext=(.12,.12),xycoords='axes fraction',arrowprops=dict(arrowstyle='-|>',color=ORANGE,lw=2.1))

def state_axes(ax,limits=(XLIM,YLIM)):
    ax.set(xlim=limits[0],ylim=limits[1],xlabel='Global PC1',ylabel='Global PC2')
    ax.axhline(0,color='.9',lw=.5,zorder=0);ax.axvline(0,color='.9',lw=.5,zorder=0)

def save(fig,stem):
    for ext in ['pdf','svg','png']:fig.savefig(ROOT/'outputs'/(stem+'.'+ext),dpi=200,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def main():
    plt.rcParams.update({'font.family':'Arial','font.size':7,'axes.titlesize':8,'axes.titleweight':'bold',
                         'axes.linewidth':.6,'pdf.fonttype':42,'svg.fonttype':'none'})
    a=load();models=fits()
    main=json.loads((ROOT/'outputs/SourceData_ExtendedData_Fig4.json').read_text())[1:]
    fig,axes=plt.subplots(3,4,figsize=(12,8.2));fig.subplots_adjust(wspace=.52,hspace=.66,bottom=.12)
    axs=axes.ravel()
    for j,name in enumerate(NAMES):
        ax=axs[j];field=np.array(main[j]['blocks'][0]['rows']);nx=len(np.unique(field[:,0]));ny=len(np.unique(field[:,1]))
        ax.streamplot(field[:nx,0],field[::nx,1],field[:,4].reshape(ny,nx),field[:,5].reshape(ny,nx),density=1.15,color='#466f9f' if j==0 else '#32785d',linewidth=.6,arrowsize=.6)
        for x,y,label in main[j]['blocks'][1]['rows']:ax.scatter(x,y,s=24,marker='P' if j==0 else 'D' if label=='S' else 'o',c='#C54945' if j==0 else 'black' if label=='S' else '#32785d',zorder=5)
        if j:
            ax.axvline(0,ls='--',c=ORANGE,lw=.8)
            ax.text(-1,-.65,'L',ha='center',color='#32785d');ax.text(1,.65,'R',ha='center',color='#32785d')
        if j!=1:ax.annotate('',xy=(.3,.2),xytext=(.12,.12),xycoords='axes fraction',arrowprops=dict(arrowstyle='-|>',color=ORANGE,lw=2.1))
        ax.set(xlim=(-2.4,2.4),ylim=(-2,2),xlabel='$Z_1$',ylabel='$Z_2$',title=name+' model')
        ax.set_title(name+' model',pad=15)
        ax.text(.5,1.02,'Dynamics parameters: '+str(COUNTS[name]),transform=ax.transAxes,ha='center',fontsize=6)
    curves(axs[3],main[3]['blocks'][0],thin=True);curves(axs[3],main[3]['blocks'][1]);state_axes(axs[3]);axs[3].set_title('Empirical trajectories')
    ids=np.flatnonzero(correct_mask(a));ends=np.array([a['states'][ids[np.isclose(a['duration'][ids],d)]].mean(0)[interval_mask(a,d)][-1] for d in DURATIONS])
    guide=np.array([ends[:4].mean(0),ends[4:].mean(0)])
    for j,name in enumerate(NAMES):
        ax=axs[4+j];f=np.array(main[4+j]['blocks'][0]['rows'])
        ax.quiver(f[:,0],f[:,1],f[:,5],f[:,6],angles='xy',scale_units='xy',scale=1,width=.002,alpha=.75,color='#466f9f' if j==0 else '#32785d')
        curves(ax,main[4+j]['blocks'][1]);state_axes(ax);geometry(ax,name,models[name]['model'],guide)
        ax.set_title(name+' field')
    ax=axs[7]
    for i,row in enumerate(evaluate(a,models)[1:]):
        ax.barh(i,row['fit_term'],.46,color='#DB822D');ax.barh(i,row['complexity_term'],.46,left=row['fit_term'],color='#4C749F')
        ax.plot(row['delta_bic'],i,'ko',ms=3);ax.annotate(f"{row['delta_bic']:.2f}",(row['delta_bic'],i),xytext=(5,0),textcoords='offset points',va='center')
    ax.set(yticks=[0,1],yticklabels=['Auto-\nBistable','Driven-\nBistable'],xlim=(0,1000),ylim=(-.6,1.6),xlabel='Contribution to ΔBIC',title='BIC relative to Linear')
    ax.legend(handles=[Line2D([0],[0],color=c,lw=5,label=t) for c,t in [('#DB822D','Fit term'),('#4C749F','Complexity')]],frameon=False,fontsize=6,loc='upper right')
    ax=axs[8];rates=main[8]['blocks'][1]['rows']
    for name,color in zip(NAMES[1:],['#A06364','#30559B']):
        r=[x for x in rates if x[0]==name];ax.plot(range(8),[100*x[-1] for x in r],'o-',ms=3,lw=1,color=color,label=name)
    ax.set(ylim=(0,15),yticks=[0,5,10,15],xticks=range(8),xticklabels=[f'{d:.2f}' for d in DURATIONS],xlabel='Duration (s)',ylabel='Terminal-state reaching (%)',title='Long-horizon terminal states');ax.tick_params(axis='x',rotation=45);ax.legend(frameon=False,fontsize=6)
    for j,name in enumerate(NAMES):
        ax=axs[9+j];blocks=main[9+j]['blocks']
        curves(ax,blocks[0],gray=True);curves(ax,blocks[1],thin=True);curves(ax,blocks[2]);state_axes(ax);geometry(ax,name,models[name]['model'],guide);ax.set_title(name+' rollouts')
    for i,ax in enumerate(axs):ax.text(-.24,1.16,chr(97+i),transform=ax.transAxes,fontsize=13,fontweight='bold')
    fig.legend(handles=[Line2D([0],[0],color=c,lw=2,label=f'{d:.2f} s') for d,c in zip(DURATIONS,PALETTE)],ncol=8,frameon=False,loc='lower center',bbox_to_anchor=(.5,.015))
    save(fig,'ExtendedData_Fig4')
    supp=json.loads((ROOT/'outputs/SourceData_Supplementary_Response_Fig1.json').read_text())[1:]
    fig,axes=plt.subplots(2,4,figsize=(12,5.5));fig.subplots_adjust(wspace=.52,hspace=.7,bottom=.15)
    axs=axes.ravel();curves(axs[0],supp[0]['blocks'][0],choice=True,thin=True);curves(axs[1],supp[1]['blocks'][0],choice=True)
    allpts=np.array([r[-2:] for r in supp[0]['blocks'][0]['rows']]);lo=allpts.min(0);hi=allpts.max(0);pad=.075*(hi-lo);lim=((lo[0]-pad[0],hi[0]+pad[0]),(lo[1]-pad[1],hi[1]+pad[1]))
    for k in [2,3]:
        for bi,block in enumerate(supp[k]['blocks']):
            for row in block['rows']:
                choice=row[2] if bi==0 else row[1]
                axs[k].scatter(*row[-2:],s=7 if bi==0 else 28,marker='o' if bi==0 else 'D',facecolors=CHOICE[int(choice)] if bi==0 else 'none',edgecolors='none' if bi==0 else CHOICE[int(choice)],alpha=.65 if bi==0 else 1,lw=.8)
    for ax,title in zip(axs[:4],['Individual trajectories','16 condition means','Starting-point distribution','Endpoint distribution']):state_axes(ax,lim);ax.set_title(title)
    for name,ls,marker in zip(NAMES[1:],['-','--'],['o','s']):
        for c in [1,2]:
            r=[row for row in supp[4]['blocks'][1]['rows'] if row[0]==name and row[2]==c]
            axs[4].plot(range(8),[100*x[-1] for x in r],ls=ls,marker=marker,color=CHOICE[c],ms=3,lw=.8)
    axs[4].set(ylim=(0,15),yticks=[0,5,10,15],xticks=range(8),xticklabels=[f'{d:.2f}' for d in DURATIONS],xlabel='Duration (s)',ylabel='Terminal-state reaching (%)',title='Long-horizon terminal states');axs[4].tick_params(axis='x',rotation=45)
    axs[4].legend(handles=[Line2D([0],[0],c='.3',ls=ls,marker=m,label=n) for n,ls,m in zip(NAMES[1:],['-','--'],['o','s'])],frameon=False,fontsize=6)
    guide=np.array([a['endpoints'][:8].mean(0),a['endpoints'][8:].mean(0)])
    for j,name in enumerate(NAMES):
        ax=axs[5+j];blocks=supp[5+j]['blocks'];curves(ax,blocks[0],gray=True);curves(ax,blocks[1],choice=True,thin=True);curves(ax,blocks[2],choice=True)
        state_axes(ax);geometry(ax,name,models[name]['model'],guide);ax.set_title(name+' rollouts')
    for i,ax in enumerate(axs):ax.text(-.24,1.16,chr(97+i),transform=ax.transAxes,fontsize=13,fontweight='bold')
    fig.legend(handles=[Line2D([0],[0],c=CHOICE[c],lw=2,label='Chosen '+s) for c,s in [(1,'short'),(2,'long')]]+[Line2D([0],[0],c='.5',lw=1,label='Observed mean')],ncol=3,frameon=False,loc='lower center')
    save(fig,'Supplementary_Response_Fig1')

if __name__=='__main__':main()
