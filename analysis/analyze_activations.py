"""ExpertFlow - Expert Activation Analysis. Generates publication-quality figures."""
import argparse, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform, jensenshannon

plt.rcParams.update({"font.size":11,"font.family":"serif","axes.labelsize":12,
    "axes.titlesize":13,"figure.dpi":150,"savefig.dpi":300,"savefig.bbox":"tight"})
COLORS = sns.color_palette("Set2", 10)

def load_routing_data(fp):
    with open(fp) as f: return json.load(f)

def gini(values):
    v = np.sort(np.array(values, dtype=float))
    if v.sum()==0: return 0.0
    n=len(v); idx=np.arange(1,n+1)
    return (2*np.sum(idx*v)-(n+1)*np.sum(v))/(n*np.sum(v))

def extract_counts(data):
    nl,ne,tk = data["num_layers"],data["num_experts"],data["top_k"]
    counts=np.zeros((nl,ne),dtype=np.int64)
    temporal=[]; coact=np.zeros((nl,ne,ne),dtype=np.int64)
    for r in data["results"]:
        rc=np.zeros((nl,ne),dtype=np.int64)
        for rd in r["routing_data"]:
            L=rd["layer_idx"]
            if L>=nl: continue
            idx=np.array(rd["top_indices"])
            if idx.ndim==1: idx=idx.reshape(-1,tk)
            for te in idx:
                for e in te:
                    if 0<=e<ne: counts[L][e]+=1; rc[L][e]+=1
                for ii in range(len(te)):
                    for jj in range(ii+1,len(te)):
                        ei,ej=int(te[ii]),int(te[jj])
                        if 0<=ei<ne and 0<=ej<ne:
                            coact[L][ei][ej]+=1; coact[L][ej][ei]+=1
        temporal.append(rc)
    return counts, temporal, coact

def plot_heatmap(counts, mn, ds, out):
    nl,ne=counts.shape
    freq=counts/(counts.sum(axis=1,keepdims=True)+1e-10)
    fig,ax=plt.subplots(figsize=(max(8,ne*0.5),max(6,nl*0.25)))
    im=ax.imshow(freq,aspect="auto",cmap="YlOrRd",interpolation="nearest")
    ax.set_xlabel("Expert Index"); ax.set_ylabel("Layer Index")
    ax.set_title(f"Expert Activation Frequency - {mn} ({ds})")
    if ne<=16: ax.set_xticks(range(ne))
    plt.colorbar(im,ax=ax,label="Activation Proportion",shrink=0.8)
    fig.savefig(out/f"heatmap_{mn}_{ds}.pdf"); fig.savefig(out/f"heatmap_{mn}_{ds}.png")
    plt.close(fig)

def plot_gini(counts, mn, ds, out):
    ginis=[gini(counts[l]) for l in range(counts.shape[0])]
    fig,ax=plt.subplots(figsize=(10,4))
    ax.bar(range(len(ginis)),ginis,color=COLORS[0],edgecolor="black",linewidth=0.5)
    ax.set_xlabel("Layer"); ax.set_ylabel("Gini Coefficient")
    ax.set_title(f"Expert Activation Skew - {mn} ({ds})")
    ax.axhline(y=np.mean(ginis),color="red",linestyle="--",label=f"Mean={np.mean(ginis):.3f}")
    ax.legend(); ax.set_ylim(0,max(0.5,max(ginis)*1.2))
    fig.savefig(out/f"gini_{mn}_{ds}.pdf"); fig.savefig(out/f"gini_{mn}_{ds}.png")
    plt.close(fig); return ginis

def plot_agg_freq(counts, mn, ds, out):
    ne=counts.shape[1]; agg=counts.sum(axis=0); freq=agg/agg.sum()
    si=np.argsort(freq)[::-1]; sf=freq[si]
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    cb=[COLORS[1] if f>1.5/ne else (COLORS[3] if f<0.5/ne else COLORS[0]) for f in sf]
    axes[0].bar(range(ne),sf,color=cb,edgecolor="black",linewidth=0.3)
    axes[0].axhline(y=1.0/ne,color="red",linestyle="--",alpha=0.7,label=f"Uniform={1.0/ne:.4f}")
    axes[0].set_xlabel("Expert (sorted)"); axes[0].set_ylabel("Proportion")
    axes[0].set_title(f"Aggregate Frequency - {mn}"); axes[0].legend()
    cum=np.cumsum(sf)
    axes[1].plot(range(1,ne+1),cum,"o-",color=COLORS[2],markersize=4)
    axes[1].axhline(y=0.5,color="gray",linestyle=":",alpha=0.5)
    axes[1].axhline(y=0.8,color="gray",linestyle=":",alpha=0.5)
    axes[1].set_xlabel("Top-N Experts"); axes[1].set_ylabel("Cumulative Share")
    axes[1].set_title(f"Cumulative Share - {mn}")
    n50=int(np.searchsorted(cum,0.5)+1); n80=int(np.searchsorted(cum,0.8)+1)
    fig.tight_layout()
    fig.savefig(out/f"agg_freq_{mn}_{ds}.pdf"); fig.savefig(out/f"agg_freq_{mn}_{ds}.png")
    plt.close(fig)
    return {"top_share":float(sf[0]),"ratio":float(sf[0]/max(sf[-1],1e-10)),"n50":n50,"n80":n80,"gini_agg":gini(agg)}

def plot_temporal(temporal, mn, ds, out):
    nr=len(temporal)
    if nr<10: return {}
    agg=np.array([t.sum(axis=0) for t in temporal]); ne=agg.shape[1]
    ml=min(50,nr//2); ac=[]
    for lag in range(1,ml+1):
        cs=[]
        for e in range(ne):
            s=agg[:,e].astype(float)
            if s.std()>0:
                c=np.corrcoef(s[:-lag],s[lag:])[0,1]
                if not np.isnan(c): cs.append(c)
        ac.append(np.mean(cs) if cs else 0)
    fig,ax=plt.subplots(figsize=(10,4))
    ax.plot(range(1,ml+1),ac,"o-",color=COLORS[4],markersize=3)
    ax.set_xlabel("Lag (requests)"); ax.set_ylabel("Autocorrelation")
    ax.set_title(f"Temporal Stability - {mn} ({ds})")
    ax.axhline(y=0,color="gray",linestyle="--",alpha=0.5); ax.set_ylim(-0.2,1.0)
    fig.savefig(out/f"temporal_{mn}_{ds}.pdf"); fig.savefig(out/f"temporal_{mn}_{ds}.png")
    plt.close(fig)
    # rank stability
    w=min(50,nr//4)
    if w>=5:
        fig,ax=plt.subplots(figsize=(12,5)); rr=[]
        for st in range(0,nr-w,max(1,w//2)):
            wc=agg[st:st+w].sum(axis=0); rr.append(np.argsort(np.argsort(-wc)))
        rr=np.array(rr)
        for e in range(min(ne,8)): ax.plot(rr[:,e],label=f"Expert {e}",alpha=0.7)
        ax.set_xlabel("Window"); ax.set_ylabel("Rank (0=hottest)")
        ax.set_title(f"Rank Stability - {mn}"); ax.legend(ncol=2,fontsize=8); ax.invert_yaxis()
        fig.savefig(out/f"rank_{mn}_{ds}.pdf"); fig.savefig(out/f"rank_{mn}_{ds}.png")
        plt.close(fig)
    return {"ac1":float(ac[0]),"ac5":float(ac[4]) if len(ac)>4 else 0}

def plot_coact(coact, mn, ds, out):
    agg=coact.sum(axis=0).astype(float); t=agg.sum()
    if t>0: agg/=t
    ne=agg.shape[0]
    fig,axes=plt.subplots(1,2,figsize=(14,6))
    d=agg.copy(); np.fill_diagonal(d,0)
    axes[0].imshow(d,cmap="Blues",interpolation="nearest")
    axes[0].set_xlabel("Expert"); axes[0].set_ylabel("Expert")
    axes[0].set_title(f"Co-activation - {mn}")
    dist=1-agg/(agg.max()+1e-10); np.fill_diagonal(dist,0); dist=(dist+dist.T)/2
    try:
        Z=linkage(squareform(dist,checks=False),method="ward")
        dendrogram(Z,ax=axes[1],leaf_font_size=8)
        axes[1].set_title(f"Clustering - {mn}")
    except: axes[1].text(0.5,0.5,"N/A",transform=axes[1].transAxes,ha="center")
    fig.tight_layout()
    fig.savefig(out/f"coact_{mn}_{ds}.pdf"); fig.savefig(out/f"coact_{mn}_{ds}.png")
    plt.close(fig)

def plot_domains(ddata, mn, out):
    doms=list(ddata.keys())
    if len(doms)<2: return
    ne=None; df={}
    for dom,data in ddata.items():
        c,_,_=extract_counts(data); a=c.sum(axis=0).astype(float); a/=(a.sum()+1e-10)
        df[dom]=a; ne=ne or len(a)
    fig,axes=plt.subplots(1,len(doms),figsize=(5*len(doms),5),sharey=True)
    if len(doms)==1: axes=[axes]
    for i,(ax,dom) in enumerate(zip(axes,doms)):
        f=df[dom]; si=np.argsort(f)[::-1]
        ax.bar(range(ne),f[si],color=COLORS[i],edgecolor="black",linewidth=0.3)
        ax.axhline(y=1.0/ne,color="red",linestyle="--",alpha=0.5)
        ax.set_xlabel("Expert (sorted)"); ax.set_title(dom.capitalize())
        if i==0: ax.set_ylabel("Proportion")
    fig.suptitle(f"Domain-Specific Activation - {mn}",fontsize=14); fig.tight_layout()
    fig.savefig(out/f"domain_{mn}.pdf"); fig.savefig(out/f"domain_{mn}.png"); plt.close(fig)
    # JSD
    jsm=np.zeros((len(doms),len(doms)))
    for i,d1 in enumerate(doms):
        for j,d2 in enumerate(doms):
            jsm[i][j]=jensenshannon(df[d1]+1e-10,df[d2]+1e-10)
    fig,ax=plt.subplots(figsize=(6,5))
    ax.imshow(jsm,cmap="YlOrRd",vmin=0)
    ax.set_xticks(range(len(doms))); ax.set_yticks(range(len(doms)))
    ax.set_xticklabels([d.capitalize() for d in doms])
    ax.set_yticklabels([d.capitalize() for d in doms])
    for i in range(len(doms)):
        for j in range(len(doms)):
            ax.text(j,i,f"{jsm[i,j]:.3f}",ha="center",va="center")
    ax.set_title(f"JSD - {mn}")
    fig.savefig(out/f"jsd_{mn}.pdf"); fig.savefig(out/f"jsd_{mn}.png"); plt.close(fig)

def plot_load_imb(counts, mn, ds, out, ng=8):
    nl,ne=counts.shape
    if ne<ng: return {}
    gs=np.zeros(ng)
    for e in range(ne): gs[e%ng]+=counts[:,e].sum()
    et=counts.sum(axis=0); se=np.argsort(-et); go=np.zeros(ng)
    for e in se: go[np.argmin(go)]+=et[e]
    gs/=gs.sum(); go/=go.sum()
    fig,axes=plt.subplots(1,2,figsize=(14,5)); x=np.arange(ng); w=0.35
    axes[0].bar(x-w/2,gs,w,label="Static",color=COLORS[3],edgecolor="black")
    axes[0].bar(x+w/2,go,w,label="Balanced",color=COLORS[1],edgecolor="black")
    axes[0].axhline(y=1.0/ng,color="red",linestyle="--",alpha=0.5,label="Perfect")
    axes[0].set_xlabel("GPU"); axes[0].set_ylabel("Load Share")
    axes[0].set_title(f"GPU Load - {mn}"); axes[0].legend()
    is_=gs.std()/gs.mean(); io_=go.std()/go.mean()
    axes[1].bar(["Static","Balanced"],[is_*100,io_*100],color=[COLORS[3],COLORS[1]],edgecolor="black")
    axes[1].set_ylabel("Imbalance (CoV %)")
    for i,v in enumerate([is_*100,io_*100]):
        axes[1].text(i,v+0.3,f"{v:.1f}%",ha="center",fontweight="bold")
    fig.tight_layout()
    fig.savefig(out/f"load_{mn}_{ds}.pdf"); fig.savefig(out/f"load_{mn}_{ds}.png"); plt.close(fig)
    return {"imb_static":float(is_),"imb_opt":float(io_),"maxmin":float(gs.max()/max(gs.min(),1e-10))}

def main(args):
    rdir=Path(args.results_dir); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    print(f"{'='*60}\nExpertFlow Analysis\n{'='*60}")
    files=sorted(rdir.glob("*_routing.json")); print(f"Found {len(files)} files")
    allm={}; dd=defaultdict(dict)
    for fp in files:
        data=load_routing_data(fp); mn=data["model"]; ds=data["dataset"]
        k=f"{mn}/{ds}"
        print(f"\n--- {k} ({data['num_experts']}E, {data['num_layers']}L, {len(data['results'])}R) ---")
        counts,temporal,coact=extract_counts(data)
        print(f"  Activations: {counts.sum():,}")
        plot_heatmap(counts,mn,ds,out)
        g=plot_gini(counts,mn,ds,out)
        fm=plot_agg_freq(counts,mn,ds,out)
        tm=plot_temporal(temporal,mn,ds,out)
        plot_coact(coact,mn,ds,out)
        lm=plot_load_imb(counts,mn,ds,out)
        if ds in ("coding","chat","math"): dd[mn][ds]=data
        m={"gini_mean":float(np.mean(g)),"gini_max":float(np.max(g))}
        m.update(fm); m.update(tm); m.update(lm); allm[k]=m
        print(f"  Gini={m['gini_mean']:.3f} Ratio={m.get('ratio',0):.1f}x")
    for mn,d in dd.items():
        if len(d)>=2: plot_domains(d,mn,out)
    if allm:
        df=pd.DataFrame([{"key":k,**v} for k,v in allm.items()])
        df.to_csv(out/"summary.csv",index=False)
        print(f"\n{df.to_string()}")
    print(f"\nDone! Figures in {out}")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--results-dir",default="/home/jovyan/papers/expertflow/results/profiling")
    p.add_argument("--output-dir",default="/home/jovyan/papers/expertflow/figures")
    main(p.parse_args())
