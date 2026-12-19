"""Plot paired results with one row per training seed."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
with open("crossed.csv") as f:
    rows=list(csv.DictReader(f))
with open("capacity.csv") as f:
    cap=list(csv.DictReader(f))
def get(a,b):
    return np.array([float(r["both"])*100 for r in rows if r['streams']=='fresh'
                     and r['reader']==str(a) and r['gate']==str(b)])
learned,frozen=get(0,0),get(1,1)
full=np.array([float(r['ceiling'])==1 for r in cap if r['step']=='1536' and r['arm']=='1'])
fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.7),gridspec_kw={'width_ratios':[1.6,1]})
ink='#172d47'
blue='#006f79'
rust='#b7471e'
plt.rcParams.update({'text.color':ink})
fig.subplots_adjust(left=.09,right=.98,top=.74,bottom=.235,wspace=.56)
fig.text(.025,.92,'Order tracking on fresh sequences',fontsize=18,weight='bold')
fig.text(.025,.85,'Both AB and BA correct (%)   /   256 events   /   384 matched pairs per seed',fontsize=11)
y=np.arange(9)
ax.hlines(y,frozen,learned,color='#bccbd6',lw=2)
ax.scatter(frozen[full],y[full],s=65,facecolors='white',edgecolors=rust,lw=2,zorder=3,label='Fixed gates')
ax.scatter(frozen[~full],y[~full],s=53,color=rust,marker='x',lw=2,zorder=4)
ax.scatter(learned,y,s=23,color=blue,zorder=5,label='Learned gates')
ax.set(yticks=y,yticklabels=[str(s) for s in range(92601,92610)],xticks=[0,25,50,75,100],xlim=(-4,104),ylim=(8.6,-.6))
ax.grid(axis='x',color='#e6ecf2')
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=6,colors=ink)
ax.legend(loc='lower center',bbox_to_anchor=(.5,-.30),ncol=2,frameon=False)
ax.set_title('Matched training and test gates',fontsize=12,weight='bold',pad=11)
m=np.array([[get(a,b).mean() for b in range(2)] for a in range(2)])
bx.imshow(m,cmap='Blues',vmin=0,vmax=100)
bx.set(xticks=[0,1],yticks=[0,1],xticklabels=['Learned','Fixed'],yticklabels=['Learned','Fixed'],ylabel='Gates in training',xlabel='Gates at test')
bx.tick_params(length=0,pad=6,colors=ink)
bx.spines[:].set_visible(False)
bx.set_title('Gate exchange across models',fontsize=12,weight='bold',pad=11)
for (r,c),v in np.ndenumerate(m):
    bx.text(c,r,f'{v:.2f}%',ha='center',va='center',fontsize=15,weight='bold',color='white' if v>60 else ink)
fig.text(.025,.022,'The cross marks the only fixed-gate seed whose oblique states cannot determine all order labels.',fontsize=9.3)
fig.savefig('paired.png',dpi=160,facecolor='white')
