"""Plot the measured edge contrasts and OOF errors without treating repeats as conditions."""
import numpy as np,json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import sys
home=Path(sys.argv[1])
rec=json.loads((home/'local.json').read_text())
cells=rec["cell"]
mpl.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.titlesize':10,'axes.titleweight':'bold','xtick.labelsize':8.5,'ytick.labelsize':8.5,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'pdf.fonttype':42})
fig,(a,b)=plt.subplots(1,2,figsize=(6.95,2.64))
fig.subplots_adjust(left=.106,right=.99,top=.724,bottom=.182,wspace=.39)
blue='#0072B2';orange='#D55E00'
for ax in [a,b]:
 ax.grid(axis='y',lw=.55,color='#dddddd')
 ax.set_axisbelow(True)
 ax.set(xlim=(.44,3.56),xticks=[1,2,3],xticklabels=['1','3','5'],xlabel='Launch power (dBm)')
for i,lp in enumerate([1,3,5],1):
 v=np.array([[x[3],*x[5:]] for x in cells if x[2]==lp])
 a.scatter(i+np.array([-.16,-.06,.06,.16]),v[:,0],marker='o',s=21,facecolor='white',edgecolor='#48515A',linewidth=.86,zorder=4)
 a.hlines(v[:,0].mean(),i-.26,i+.26,color='#14191d',lw=1.6,zorder=3)
 for j,c in enumerate([blue,orange]):
  n=v[:,j+1].sum();k=v[:,j+3].sum();x=i+(.17 if j else -.17)
  b.bar(x,100*k/n,color=c,width=.31)
  b.text(x,100*k/n+3,f'{k:.0f}/{n:.0f}',fontsize=7.1,ha='center',va='bottom',rotation=0)
a.set(ylim=(-2.5,-1.35),yticks=[-2.4,-2.2,-2,-1.8,-1.6,-1.4],ylabel='75 GHz minus open (dB)',title='(a) Spectral edge contrast')
b.set(ylim=(0,117),yticks=[0,25,50,75,100],ylabel='False alarms (%)',title='(b) Five-class errors')
a.legend([Line2D([0],[0],color='#48515A',marker='o',markerfacecolor='white',ls='none',ms=5),Line2D([0],[0],color='black')],['Cell','Mean'],loc='lower center',bbox_to_anchor=(.5,1.11),ncol=2,fontsize=8.5)
b.legend([mpl.patches.Patch(color=c) for c in [blue,orange]],['Open','75 GHz'],loc='lower center',bbox_to_anchor=(.5,1.11),ncol=2,fontsize=8.5)
for ext,dpi in [('pdf',320),('png',320),('preview.png',145)]:fig.savefig(home/('normal_power.'+ext),dpi=dpi)
