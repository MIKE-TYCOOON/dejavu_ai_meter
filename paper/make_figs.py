# Figures for the déjà vu / AI-meter paper. All numbers copied from analysis outputs:
#   analysis/dose_response_two_seeds_output.txt (dose-response, 2 seeds), analysis/ai_meter_two_seeds_output.txt (meter), analysis/ai_meter_two_seeds_output.txt + dv8 notes (baselines).
import os as _os, glob as _glob
def find_nb(name):
    """Locate a file by name anywhere under <repo>/experiments/."""
    d=_os.path.dirname(_os.path.abspath(__file__))
    while not _os.path.isdir(_os.path.join(d,'experiments')): d=_os.path.dirname(d)
    h=_glob.glob(_os.path.join(d,'experiments','**',name),recursive=True)
    if not h: raise FileNotFoundError(name)
    return h[0]
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
BLUE, ORANGE, GRAY, INK = '#257de0', '#f47230', '#8a8a8a', '#222222'
plt.rcParams.update({'font.size':8,'axes.edgecolor':'#9c9c9c','axes.linewidth':0.6,'xtick.color':'#555','ytick.color':'#555',
                     'axes.labelcolor':INK,'font.family':'serif','legend.frameon':False})
OUT=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'figs')+'/'

# ---------- Figure 1: dose-response ----------
f=np.array([10,25,50,100])
hc3={0:[0.0044,0.0123,0.0122,0.0221],1:[0.0054,0.0173,0.0137,0.0312]}; hc3_noise=[0.0003,0.0046]; k_hc3=0.0242
m4={0:[0.0062,0.0115,0.0133,0.0187],1:[0.0063,0.0120,0.0162,0.0239]}; m4_noise=[-0.0019,0.0047]; k_m4=0.0214
fig,ax=plt.subplots(figsize=(3.4,2.4))
xx=np.linspace(0,100,200)
for d,noise,k,c,lab,dx in [(hc3,hc3_noise,k_hc3,BLUE,'HC3',-1.2),(m4,m4_noise,k_m4,ORANGE,'M4',1.2)]:
    s=np.array([d[0],d[1]]); mean=s.mean(0)
    ax.plot(xx,k*np.sqrt(xx/100),ls='--',lw=1,color=c,alpha=0.8)
    ax.vlines(f+dx,s.min(0),s.max(0),color=c,lw=1.5,alpha=0.6)
    ax.plot(np.r_[0,f]+dx,np.r_[0,mean],'o-',color=c,lw=2,ms=4.5,mec='white',mew=0.8,label=lab,zorder=3)
    ax.plot([dx,dx],[min(noise),max(noise)],color=c,lw=1.5,alpha=0.6)
    ax.plot(dx,np.mean(noise),'o',mfc='white',mec=c,ms=4.5,mew=1.2,zorder=3)
ax.axhline(0,color='#cfcfcf',lw=0.6,zorder=0)
ax.set_xlabel('share of CC-MAIN-2025-26 in the training mix (%)')
ax.set_ylabel(r'$\Delta$gap vs. 0% (bits/byte)')
ax.set_xticks([0,10,25,50,100]); ax.spines[['top','right']].set_visible(False)
ax.grid(axis='y',color='#ececec',lw=0.6); ax.set_axisbelow(True)
ax.legend(loc='upper left',handlelength=1.5)
ax.text(3,-0.0045,'hollow: second 2021 dump (noise)',fontsize=6.5,color='#555')
fig.tight_layout(); fig.savefig(OUT+'dose_response.pdf'); fig.savefig(OUT+'dose_response.png',dpi=200)

# ---------- Figure 2: AI-meter ----------
fig,(a,b)=plt.subplots(1,2,figsize=(6.8,2.5),gridspec_kw={'width_ratios':[1,1.25]})
true=np.array([2,5,15,20]); est=np.array([1.0,6.2,17.1,19.6]); lo=np.array([0.3,2.9,12.6,15.9]); hi=np.array([4.2,10.1,21.3,23.8])
a.plot([0,26],[0,26],color='#cfcfcf',lw=0.8,zorder=0)
a.vlines(true,lo,hi,color=BLUE,lw=1.5,alpha=0.7)
a.plot(true,est,'o',color=BLUE,ms=5,mec='white',mew=0.8,zorder=3)
for t,e in zip(true,est): a.annotate(f'{e:.1f}',(t,e),xytext=(5,-3),textcoords='offset points',fontsize=6.5,color=INK)
a.set_xlim(0,25); a.set_ylim(0,26); a.set_xlabel('hidden ChatGPT share (%)'); a.set_ylabel('meter estimate (%), 80% interval')
a.set_title('(a) blind test',fontsize=8,loc='left'); a.spines[['top','right']].set_visible(False)
yrs=np.array([2022,2023,2024,2025]); me=np.array([0.0,0.9,8.9,10.9]); mlo=np.array([0.0,0.4,5.5,np.nan]); mhi=np.array([0.3,3.4,12.5,np.nan])
ph=np.array([0.0,4.2,5.1,7.4])
b.vlines(yrs[:3],mlo[:3],mhi[:3],color=BLUE,lw=1.5,alpha=0.7)
b.plot(yrs[:3],me[:3],'o-',color=BLUE,lw=2,ms=5,mec='white',mew=0.8,label='AI-meter (2 seeds)',zorder=3)
b.plot([2024,2025],[8.9,10.9],':',color=BLUE,lw=1.5)
b.plot(2025,10.9,'o',mfc='white',mec=BLUE,ms=5,mew=1.2,label='AI-meter (1 seed)',zorder=3)
b.plot(yrs,ph,'s--',color=ORANGE,lw=1,ms=3.5,label='marker-phrase count',zorder=2)
b.plot([2024.45,2025.45],[10.1,16.1],'D',color=GRAY,ms=3.5,label='Pangram, Jun. (Russell et al.)',zorder=2)
b.set_xticks(yrs); b.set_xticklabels(['2022-49','2023-50','2024-51','2025-26'])
b.set_xlabel('Common Crawl dump (FineWeb)'); b.set_ylabel('estimated AI share (%)'); b.set_ylim(-0.5,18)
b.set_title('(b) web by crawl date',fontsize=8,loc='left'); b.spines[['top','right']].set_visible(False)
b.grid(axis='y',color='#ececec',lw=0.6); b.set_axisbelow(True)
b.legend(loc='upper left',fontsize=6.5,handlelength=1.6)
fig.tight_layout(); fig.savefig(OUT+'meter.pdf'); fig.savefig(OUT+'meter.png',dpi=200)
print('ok')
