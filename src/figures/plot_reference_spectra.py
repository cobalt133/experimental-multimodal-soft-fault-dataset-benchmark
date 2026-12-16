"""Run from the package root: python src/figures/plot_reference_spectra.py . output_dir
Optional: supply matched_auc.csv in output_dir for the matched-condition composite."""
import sys,io
from pathlib import Path
import numpy as np,pandas as pd,h5py
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
r=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
d=pd.read_csv(r/'data_dictionary/capture_index.csv')
f=pd.read_csv(r/'data_dictionary/psd_frequency_axis.csv').frequency_center_ghz.to_numpy()
assert np.allclose(f,(np.arange(512)-256)*.5+7.5/32)
path=Path(sys.argv[3]) if len(sys.argv)>3 else r/'data/tensors/shard.h5'
src=path if path.is_file() else io.BytesIO(b''.join(u.read_bytes() for u in sorted(path.parent.glob('shard.h5.part-*'))))
with h5py.File(src) as h:
 ix=d.tensor_index.to_numpy()
 assert (h['sample_id'][:][ix].astype(str)==d.sample_id).all()
 P=h['psd_seq'][:][ix].astype(float)
cc=['distance_km','modulation','launch_power_dbm']
common=d.groupby(cc).diagnosis_label.transform('nunique').eq(5)
N=d.diagnosis_label.eq('normal')
A=N&d.wss_bandwidth_ghz.isna();B=N&d.wss_bandwidth_ghz.eq(75)
assert (A|B).equals(N) and common.sum()==1867 and d[common].groupby(cc).ngroups==10
series=[A,B]+[d.diagnosis_label.eq(x) for x in ('attenuation','edfa','wss_offset','wss_bandwidth')]
S=np.array([P[common&mask].mean(0) for mask in series])
print("Fig. 5 counts",[sum(common&mask) for mask in series])
mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':9.5,'axes.labelsize':9.5,'axes.titlesize':10,'legend.fontsize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'axes.linewidth':.65,'axes.edgecolor':'#434b54','axes.axisbelow':True,'axes.grid':True,'grid.color':'#dfe4e9','grid.linewidth':.42,'pdf.fonttype':42,'legend.frameon':False,'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.pad':2,'ytick.major.pad':2,'mathtext.fontset':'stix','axes.labelpad':2})
def save(fig,name):
 for ext,dpi in [('pdf',320),('png',320)]:fig.savefig(out/(name+'.'+ext),dpi=dpi,facecolor='white')
 fig.savefig(out/(name+'_check.png'),dpi=165)
 plt.close(fig)
blue='#00639B';orange='#ce520a';green='#008362';purple='#975390'
colors=[blue,orange,'#a67321',purple,'#32404b',green]
styles=['-',(0,(4,2)),(0,(1,1.45)),(0,(5,1,1,1)),(0,(6,2)),(0,(3,1,1,1))]
names=['Normal (open)','Normal (75 GHz)','VOA','EDFA','WSS offset','WSS narrowing']
fig=plt.figure(figsize=(7.1,2.82))
grid=fig.add_gridspec(2,3,left=.098,right=.988,top=.795,bottom=.166,hspace=.12,wspace=.125,height_ratios=[2.5,1])
for j,name in enumerate(['(a) X polarization','(b) Y polarization','(c) Coherent mixture']):
 ax=fig.add_subplot(grid[0,j]);lo=fig.add_subplot(grid[1,j],sharex=ax)
 for i in [2,3,4,5,0,1]:
  ax.plot(f,S[i,j],color=colors[i],ls=styles[i],lw=1.05 if i in (0,1) else .88)
 ax.set(xlim=(-53,53),xticks=[-40,-20,0,20,40],ylim=(0,49),yticks=[0,10,20,30,40]);ax.set_title(name,pad=3)
 ax.tick_params(labelbottom=False)
 lo.axhline(0,color='#828991',lw=.55)
 lo.plot(f,S[1,j]-S[0,j],color=orange,lw=.86)
 lo.set(ylim=(-3.6,1.5),yticks=[-2,0],xlabel='Frequency (GHz)')
 if j:ax.tick_params(labelleft=False);lo.tick_params(labelleft=False)
 else:ax.set_ylabel('Log-spectrum (dB)');lo.set_ylabel('Δ (dB)')
fig.legend([Line2D([],[],lw=1.45,color=c,ls=l) for c,l in zip(colors,styles)],names,ncol=6,loc='upper center',bbox_to_anchor=(.514,1.012),handletextpad=.36,columnspacing=1.04,handlelength=1.9)
print("ranges",S[:,:,abs(f)<53].min(),S.max(),(S[1]-S[0])[:,abs(f)<53].min(),(S[1]-S[0])[:,abs(f)<53].max())
save(fig,'psd_class_curves')
if not (out/'matched_auc.csv').exists():sys.exit()
T=pd.read_csv(out/'matched_auc.csv')
edge=(abs(f)>=33)&(abs(f)<36)
V=P[:,:2].mean(1)
U=V-V[:,abs(f)<20].mean(1)[:,None]
keys=d[cc].apply(tuple,axis=1)
masks=[A,B,d.wss_bandwidth_ghz.eq(70),d.wss_bandwidth_ghz.eq(65)]
cells=sorted(set.intersection(*[set(keys[s]) for s in masks]))
assert len(cells)==12
sp=np.array([[U[s&keys.isin([k])].mean(0) for k in cells] for s in masks])
q=pd.DataFrame(cells,columns=cc)
for i,lab in enumerate(['open','75 GHz','70 GHz','65 GHz']):q[lab]=sp[i][:,edge].mean(1)
q['delta']=q['75 GHz']-q.open
pairs=q.pivot(index=cc[1:],columns=cc[0],values='delta')
assert (pairs[960]<pairs[640]).all()
print(pairs, q.delta.median(),pairs.median(),(pairs[960]-pairs[640]).median())
q.to_csv(out/'edge_levels.csv',index=False)
inner=(abs(f)>=33)&(abs(f)<35)
q['inner']=(sp[1]-sp[0])[:,inner].mean(1)
narrow=q.pivot(index=cc[1:],columns=cc[0],values='inner')
assert (narrow[960]<narrow[640]).all()
print('33–35 GHz:',narrow.median())
fig,ax=plt.subplots(2,2,figsize=(6.5,4.18),gridspec_kw={'hspace':.82,'wspace':.33})
fig.subplots_adjust(left=.105,right=.981,top=.85,bottom=.115)
for j,km in enumerate([640,960]):
 a=ax[0,j]
 for i,lab in enumerate(['Open','75 GHz','70 GHz','65 GHz']):
  curve=sp[i][q.distance_km.eq(km)].mean(0)
  a.plot(f,curve,color=[blue,orange,green,purple][i],ls=['-','--','-.',':'][i],lw=1.25,label=lab)
 a.set(xlim=(20,44),xticks=[20,25,30,35,40],xlabel='Frequency (GHz)',ylim=(-34,4),yticks=[-30,-20,-10,0],title=['(a) 640 km · two passes','(b) 960 km · three passes'][j])
 a.axvspan(33,36,color='#adb8c2',alpha=.27,zorder=0)
ax[0,0].set_ylabel('Relative level (dB)')
fig.legend(*ax[0,0].get_legend_handles_labels(),ncol=4,loc='upper center',bbox_to_anchor=(.51,1.005))
for a in ax.flat:
 a.spines[['top','right']].set_visible(False)
a=ax[1,0];xx=np.arange(6)
for i in xx:a.plot([i,i],pairs.iloc[i],lw=1.45,color='#9fadb8')
for km,c,mark in [(640,blue,'o'),(960,orange,'s')]:a.scatter(xx,pairs[km],s=22,color=c,marker=mark,label=str(km)+' km',zorder=4)
a.set(ylabel='Edge contrast (dB)',xticks=xx,xticklabels=['1','3','5']*2,xlim=(-.46,5.46),ylim=(-2.41,-1.19),yticks=[-2.3,-2,-1.7,-1.4],title='(c) 75 GHz minus open')
a.axvline(2.5,lw=.6,color='#9fadb8')
a.text(.24,-.25,'16QAM · LP (dBm)',ha='center',va='top',transform=a.transAxes,fontsize=8.5)
a.text(.76,-.25,'QPSK · LP (dBm)',ha='center',va='top',transform=a.transAxes,fontsize=8.5)
a.legend(ncol=2,loc='upper center',fontsize=8.1,borderpad=0,columnspacing=1.1,handlelength=1)
a=ax[1,1];xx=np.arange(3);vals=T.auc.to_numpy().reshape(3,2)
for i in xx:a.plot([i-.07,i+.07],vals[i],color='#9fadb8',lw=1.45)
for j,c,mark,lab in [(0,blue,'o','Open'),(1,orange,'s','75 GHz')]:a.scatter(xx+(2*j-1)*.07,vals[:,j],color=c,s=23,marker=mark,label=lab,zorder=4)
a.set(xlim=(-.44,2.44),xticks=xx,xticklabels=['70 GHz','+4 GHz','EDFA −1 dB'],ylim=(.80,1.07),yticks=[.8,.85,.9,.95,1],ylabel='ROC AUC',title='(d) Detection by reference')
a.legend(ncol=2,loc='upper center',fontsize=8.1,borderpad=0,columnspacing=1.1,handlelength=1)
save(fig,'wss_evidence')

