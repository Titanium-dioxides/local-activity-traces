"""Regenerate vector figures from the reported training and evaluation records."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from schedule import *
from stories import R
plt.rcParams.update({'font.size':9.3,'font.family':'DejaVu Sans','pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':'#9bacb6','text.color':'#172f40','axes.labelcolor':'#203a4a',
                     'xtick.color':'#324e5e','ytick.color':'#324e5e','xtick.major.size':3,'ytick.major.size':0})
out=Path('paper');out.mkdir(exist_ok=True)
teal='#007263';coal='#1b384c';orange='#af4a1d';blue='#395daf';grey='#60798a'
def save(fig,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.045,metadata={'Creator':'Matplotlib','CreationDate':None})
    plt.close(fig)
def chart(ax):
    ax.grid(axis='y',color='#d9e2e7',lw=.7)
    ax.set_axisbelow(True)
def label(ax,x,y,t,**kwargs):
    ax.text(x,y,t,ha='left',va='center',**kwargs)
def architecture():
    f,ax=plt.subplots(figsize=(7,2.52))
    f.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01)
    ax.set(xlim=(0,100),ylim=(0,40));ax.axis('off')
    def box(x,y,w,h,t,col=coal,shade='#edf3f7',sz=9.0):
        ax.add_patch(patches.FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.2,rounding_size=1.0',fc=shade,ec=col,lw=.9))
        ax.text(x+w/2,y+h/2,t,ha='center',va='center',color=col,fontsize=sz,linespacing=1.42)
    def arrow(a,b,col=grey):
        ax.annotate('',b,a,arrowprops={'arrowstyle':'-|>','color':col,'lw':1.2,'shrinkA':1,'shrinkB':1})
    label(ax,0,37.7,'Earlier event',fontweight='bold',fontsize=10)
    label(ax,33,37.7,'State across events',fontweight='bold',fontsize=10)
    label(ax,67,37.7,'Current token',fontweight='bold',fontsize=10)
    box(.4,23,25.5,9.6,'Pair preference\n'+r'$z_{p,i}=\tanh(a^+_{p,i}-a^-_{p,i})$')
    box(.4,5.6,25.5,11,'Adjacent positions\n'+r'$z_{p,j}\;\times\;z_{p+1,i}$',teal,'#eaf5f1')
    box(33,23,25.7,9.6,'Node trace '+r'$U_i$'+'\n3 rates per pair')
    box(33,5.6,25.7,11,'Edge trace '+r'$E_{j\to i}$'+'\n3 rates per edge',teal,'#eaf5f1')
    box(67,23,32.4,9.6,'Opposing gains on '+r'$a_i^+,a_i^-$'+'\n'+r'$1+0.95g_i,\quad 1-0.95g_i$',orange,'#fdf1e9')
    box(67,5.6,32.4,11,'Combine with source '+r'$z_j$'+'\n'+r'$g_i=(\bar U_i+z_j\bar E_{j\to i})/2$',teal,'#eaf5f1')
    arrow((26.1,27.8),(32.6,27.8));arrow((26.1,11),(32.6,11),teal)
    arrow((59.1,11),(66.7,11),teal)
    ax.plot([59.1,62.7,62.7],[27.8,27.8,15],color=grey,lw=1.2)
    arrow((62.5,15),(66.7,15))
    arrow((83,16.9),(83,22.8),orange)
    label(ax,0,1.75,'Only the two traces cross the boundary. A query leaves both unchanged.',color=grey,fontsize=8.6)
    save(f,'gate')
def timeline():
    x=streams(89101,512)[0]
    a=(x[:,:,:,2]-R)//2
    # First scene, identical statements, different interleaving.
    a=a[:,0]
    f,ax=plt.subplots(figsize=(7,1.64));f.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01)
    ax.set(xlim=(-13,97),ylim=(-.9,3.0));ax.axis('off')
    for j,tag in enumerate(('Visit','Work','Home')):
        xx=j*17
        ax.add_patch(patches.Rectangle((xx,2.45),2.6,.35,fc=[orange,blue,teal][j]))
        label(ax,xx+3.7,2.62,tag,fontsize=9)
    for i,tag in enumerate(('IID','Gap')):
        y=1.32-1.08*i
        label(ax,-13,y+.29,tag,fontweight='bold')
        for j,kind in enumerate(a[i]):
            ax.add_patch(patches.Rectangle((j,y),.91,.6,fc=[orange,blue,teal][kind],ec='none'))
    ax.plot([14,14,50,50],[.10,.01,.01,.10],color=blue,lw=1)
    label(ax,52,2.62,'No work events at positions 15 to 50',color=blue,fontsize=8.5)
    for t in (1,16,32,48,64,80,96):
        ax.text(t-.5,-.19,str(t),ha='center',va='top',fontsize=8.4)
    label(ax,-13,-.4,'Event',fontsize=8.5)
    save(f,'timeline')
def read(f):
    return list(csv.DictReader(open(f+'.csv')))
def curves():
    rows=read('performance')
    colors=[coal,teal,orange,blue]
    f,axs=plt.subplots(1,3,figsize=(7.1,2.74))
    f.subplots_adjust(left=.06,right=.988,bottom=.20,top=.73,wspace=.28)
    for ax,key,title in zip(axs,['related','D','forced'],['Candidate hit (%)','Owner advantage (pp)','Crossed sign (%)']):
        chart(ax)
        for j,(m,name) in enumerate([('iid_linked','Linked, IID'),('gap_linked','Linked, gap'),('gap_node','Node, gap'),('gap_marginal','Marginal, gap')]):
            a=[r for r in rows if r['age']==str(STEPS[-1]) and r['kind']=='all' and r['method']==m and r['suffix']=='collision' and r['test']=='full' and r['metric']==key]
            assert [int(r['delay']) for r in a]==[0,2,8,16,32]
            ax.plot(range(5),[float(r['mean'])*100 for r in a],marker=['o','s','^','D'][j],ms=4,lw=1.6,ls=['-','-','--',':'][j],label=name,c=colors[j])
        ax.set_title(title,fontsize=9.2,fontweight='bold',loc='left',pad=6)
        ax.set_xticks(range(5),['0','2','8','16','32'])
        ax.tick_params(labelsize=8.2)
        ax.set_xlim(-.13,4.13)
        if key=='related':ax.set_ylim(0,100)
        if key=='D':ax.axhline(0,c=grey,lw=.7)
        if key=='forced':ax.axhline(50,c=grey,lw=.7)
    f.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,fontsize=8.8,bbox_to_anchor=(.5,1.028))
    f.text(.52,.02,'Intervening events (test points equally spaced)',ha='center',fontsize=8.8)
    save(f,'curves')
def primary():
    rows=read('performance_seeds')
    f,(p,q)=plt.subplots(1,2,figsize=(7,2.7),gridspec_kw={'width_ratios':[1,1.24]})
    f.subplots_adjust(left=.1,right=.98,top=.84,bottom=.16,wspace=.28)
    for ax in (p,q):chart(ax)
    p.set_title('A   Exposure per training run',loc='left',fontweight='bold',fontsize=9.4)
    q.set_title('B   Owner advantage after 32 events (pp)',loc='left',fontweight='bold',fontsize=9.4)
    p.set_yscale('log')
    for s in SEEDS:
        def pair(label):
            return 100*float(next(r['D'] for r in rows if r['age']==str(STEPS[-1]) and r['seed']==str(s) and r['method']==label and r['kind']=='all' and r['delay']=='32' and r['suffix']=='collision' and r['test']=='full'))
        c=read('exposure')
        counts=[int(next(r['gap32'] for r in c if r['seed']==str(s) and r['schedule']==key)) for key in ('iid','gap')]
        p.plot([0,1],counts,marker='.',color=grey,alpha=.68,lw=.95)
        q.plot([0,1],[pair('iid_linked'),pair('gap_linked')],marker='.',color=grey,alpha=.64,lw=.95)
    for j,m in enumerate(('iid_linked','gap_linked')):
        u=next(r for r in read('performance') if r['method']==m and r['suffix']=='collision' and r['test']=='full' and r['kind']=='all' and r['metric']=='D' and r['delay']=='32' and r['age']==str(STEPS[-1]))
        q.scatter(j,float(u['mean'])*100,c=[coal,teal][j],marker='D',s=36,edgecolors='white',zorder=5)
    q.axhline(0,c=grey,lw=.7,ls='--')
    for ax in (p,q):
        ax.set_xlim(-.23,1.23);ax.set_xticks([0,1],['IID','Gap'])
    save(f,'paired')
if __name__=='__main__':
    architecture();timeline()
    if Path('performance.csv').exists():curves();primary()
