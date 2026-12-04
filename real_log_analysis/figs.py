import json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from scipy import ndimage
from skimage.filters import threshold_otsu
plt.rcParams.update({'savefig.dpi':330,'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':200})
R=json.load(open('results.json')); U=pd.read_csv('per_log.csv')
YY,XX=np.mgrid[0:64,0:64]; RN=np.hypot(YY-31.5,XX-31.5)/31.5; INSIDE=RN<=1
C={'native':'#1b6ca8','unet':'#d1495b','classical':'#2a9d8f'}; NM={'native':'Instrument (native mesh)','unet':'U-Net (zero-shot)','classical':'Ring inversion (6 rings)'}
def hwmask(f):
    v=INSIDE&~np.isnan(f)&(f>0); th=threshold_otsu(np.log(f[v])); m=v&(np.log(f)>th)
    lab,n=ndimage.label(m,structure=np.ones((3,3))); l=lab[31:33,31:33].max()
    return (lab==l) if l>0 else np.zeros_like(m)
# ---- Fig 1 study at a glance
fig,ax=plt.subplots(figsize=(7.4,2.4)); ax.axis('off'); ax.set_xlim(0,100); ax.set_ylim(0,36)
boxes=[(1,'1. Log','50 harvested\nsandalwood logs,\ngirth 16–54 cm'),(21,'2. Survey','12 electrodes on\none ring; 108\nvoltage readings'),(41,'3. Reconstruct','three ways: instrument\nmesh, ring inversion,\nU-Net'),(61,'4. Extract','one fixed rule marks\nthe central\nheartwood region'),(81,'5. Compare','heartwood diameter\non the cut face,\nmeasured by tape')]
for x,t,d in boxes:
    ax.add_patch(FancyBboxPatch((x,8),18,22,boxstyle='round,pad=0.4,rounding_size=1.5',fc='#eef3f8',ec='#1b6ca8',lw=1))
    ax.text(x+9,27,t,ha='center',fontweight='bold',fontsize=8.5); ax.text(x+9,15.5,d,ha='center',va='center',fontsize=6.3,linespacing=1.3)
for x in (19.6,39.6,59.6,79.6): ax.annotate('',xy=(x+1.8,19),xytext=(x-0.2,19),arrowprops=dict(arrowstyle='->',color='#444'))
ax.text(50,2.2,'48 logs usable: 37 with heartwood, 11 without',ha='center',fontsize=8,style='italic')
fig.savefig('fig/fig1_glance.png',bbox_inches='tight'); plt.close()
# ---- Fig 2 reconstructions
pick=[('Large heartwood (entry 9)','20260917_055100'),('Small heartwood (entry 12)','20260917_063205'),('No heartwood (entry 34)','20260918_054250')]
fig,axs=plt.subplots(3,4,figsize=(7.2,5.6))
for i,(lab,st) in enumerate(pick):
    row=U[U.stamp==st].iloc[0]; r=row.r_cm
    for j,k in enumerate(['rhoa','native','unet','classical']):
        a=axs[i,j]; f=np.load(f'out/{st}_{k}.npy').astype(float)
        if k=='rhoa':
            a.semilogy(np.arange(1,len(f)+1),f,'.',ms=3,color='#555'); a.axhspan(76,680,color='#d1495b',alpha=.15); a.set_ylim(10,6000); a.set_xticks([1,54,108]); a.tick_params(labelsize=6)
            if i==0: a.set_title('108 readings\n(ρa, Ω·m)',fontsize=8)
            if i==2: a.set_xlabel('reading number',fontsize=6)
            continue
        g=np.where(INSIDE,f,np.nan); im=a.imshow(np.log10(g),cmap='viridis',origin='lower',extent=(-r,r,-r,r),vmin=np.log10(100),vmax=np.log10(2500))
        m=hwmask(f); a.contour(np.linspace(-r,r,64),np.linspace(-r,r,64),m.astype(float),levels=[.5],colors='white',linewidths=1.3)
        if row.real_hw>0: a.add_patch(Circle((0,0),row.real_hw/2,fill=False,ec='red',ls='--',lw=1.3))
        a.set_xticks([]);a.set_yticks([]); 
        if i==0: a.set_title(NM[k].replace(' (','\n('),fontsize=8)
        a.text(0,-r*1.18,f"{row['d_'+k]:.1f} cm",ha='center',va='top',fontsize=7)
    axs[i,0].set_ylabel(lab,fontsize=7.5,labelpad=14)
cb=fig.colorbar(im,ax=axs[:,1:],shrink=.6,pad=.02); cb.set_label('log10 resistivity (Ω·m)')
fig.text(0.5,0.02,'White line: heartwood region extracted by the rule. Red dashed circle: measured heartwood. Number: extracted diameter.',ha='center',fontsize=7)
fig.savefig('fig/fig2_examples.png',bbox_inches='tight'); plt.close()
# ---- Fig 3 scatter
fig,axs=plt.subplots(1,3,figsize=(7.2,2.7),sharey=True,sharex=True)
for a,k in zip(axs,['native','unet','classical']):
    d=U['d_'+k]; ok=~d.isna(); p=U.status=='present'
    a.scatter(U.real_hw[ok&p],d[ok&p],s=14,c=C[k],alpha=.85,label='heartwood present')
    a.scatter(U.real_hw[ok&~p],d[ok&~p],s=18,marker='x',c='k',label='no heartwood')
    a.plot([0,9],[0,9],'k:',lw=.8); a.set_xlim(-.3,8); a.set_ylim(-.3,12.5)
    s=R['main'][k]; a.set_title(f"{NM[k]}\nr = {s['diam']['r']:.2f}, bias {s['diam']['bias']:+.1f} cm",fontsize=7.5); a.set_xlabel('Measured diameter (cm)')
axs[0].set_ylabel('ERT heartwood diameter (cm)'); axs[0].legend(fontsize=6.5,frameon=False,loc='upper left')
fig.tight_layout(); fig.savefig('fig/fig3_scatter.png',bbox_inches='tight'); plt.close()
# ---- Fig 4 trade-off and centre ratio
fig,axs=plt.subplots(1,3,figsize=(7.2,2.6))
sw=pd.DataFrame(R['sweep_resistivity']); a=axs[0]; a.plot(sw['T'],sw.sens,color='#1b6ca8',label='sensitivity'); a.plot(sw['T'],sw.spec,color='#d1495b',label='specificity'); a.set_xlabel('Fixed resistivity cut-off (Ω·m)'); a.set_ylim(-.03,1.03); a.legend(fontsize=7,frameon=False); a.set_title('(a) Cut-off sweep, instrument mesh',fontsize=8)
sa=pd.DataFrame(R['sweep_area']); a=axs[1]; a.plot(sa.A,sa.sens,color='#1b6ca8'); a.plot(sa.A,sa.spec,color='#d1495b'); a.set_xlabel('Minimum heartwood area (% of cross-section)'); a.set_ylim(-.03,1.03); a.set_title('(b) Area-fraction sweep',fontsize=8)
a=axs[2]; import itertools
data=[];pos=[];cols=[]
def cr(f): 
    v=INSIDE&~np.isnan(f)&(f>0); return np.median(f[v&(RN<=.3)])/np.median(f[v&(RN>=.7)])
for q,k in enumerate(['native','unet','classical']):
    for s,(stat,off) in enumerate([('present',-.18),('absent',.18)]):
        vals=[cr(np.load(f'out/{st}_{k}.npy').astype(float)) for st,stt,d in zip(U.stamp,U.status,U['d_'+k]) if stt==stat and not np.isnan(d)]
        bp=a.boxplot(vals,positions=[q+off],widths=.3,patch_artist=True,showfliers=False); 
        for b in bp['boxes']: b.set(facecolor=C[k] if stat=='present' else 'white',edgecolor=C[k])
        for m in bp['medians']: m.set(color='k')
a.set_yscale('log'); a.axhline(1,color='gray',ls=':'); a.set_xticks([0,1,2]); a.set_xticklabels(['native','U-Net','ring'],fontsize=7); a.set_ylabel('Centre / rim resistivity'); a.set_title('(c) Filled: heartwood; open: none',fontsize=8)
fig.tight_layout(); fig.savefig('fig/fig4_tradeoff.png',bbox_inches='tight'); plt.close()
# ---- Fig 5 U-Net range
ur=R['unet_range']; fig,axs=plt.subplots(1,2,figsize=(7.2,2.6))
meds=[]; 
for st in U.stamp[U.d_unet.notna()]:
    meds.append(np.nanmedian(np.load(f'out/{st}_rhoa.npy')))
a=axs[0]; a.hist(np.log10(meds),bins=14,color='#999',ec='w'); a.axvspan(np.log10(76),np.log10(680),color='#d1495b',alpha=.2); a.set_xlabel('log10 median apparent resistivity (Ω·m)'); a.set_ylabel('Number of logs'); a.set_title('(a) Real data vs training input range (shaded)',fontsize=8)
a=axs[1]; um=[np.median(np.load(f'out/{st}_unet.npy').astype(float)[INSIDE]) if d==d else np.nan for st,d in zip(U.stamp,U.d_unet)]
e=np.abs(U.d_unet-U.real_hw); ec=np.abs(U.d_classical-U.real_hw)
a.scatter(np.log10(um),e,s=14,c=C['unet'],label='U-Net'); a.scatter(np.log10(um),ec,s=14,c=C['classical'],marker='s',label='Ring inversion'); a.axvline(4,color='gray',ls=':'); a.set_xlabel('log10 median U-Net resistivity (Ω·m)'); a.set_ylabel('Absolute error (cm)'); a.legend(fontsize=7,frameon=False); a.set_title('(b) Error vs U-Net output level',fontsize=8)
fig.tight_layout(); fig.savefig('fig/fig5_range.png',bbox_inches='tight'); plt.close()
