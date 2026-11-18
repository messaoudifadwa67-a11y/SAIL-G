"""Compromis fuite–utilité de la mémoire bruitée (figure 8 de l'article), lu dans criblage_resume.csv.

Usage : python scripts/fig_privacy_tradeoff.py [criblage_resume.csv] [dossier_sortie]
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"pdf.fonttype":42,"savefig.dpi":600})
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CSV = sys.argv[1] if len(sys.argv) > 1 else None
if CSV is None:
    from _paths import drive_root
    CSV = drive_root() + "/SAIL_MIA/criblage_restmdd/criblage_resume.csv"
OUTDIR = sys.argv[2] if len(sys.argv) > 2 else "figures_out"
os.makedirs(OUTDIR, exist_ok=True)
res = pd.read_csv(CSV)
D = {int(k): [(float(r.FUITE), float(r.UTILITE_TSTR)) for _, r in g.sort_values("tau").iterrows()]
     for k, g in res.groupby("k")}
TAU=sorted(res.tau.unique().tolist()); C={1:"#1f77b4",2:"#ff7f0e",4:"#2ca02c",8:"#d62728"}; MK={0:"o",1:"s",2:"^",4:"v",8:"P"}
for lang in ("en","fr"):
    L = dict(en=dict(x="Leakage: AUC of the strongest membership attack (0.5 = chance)", y="Utility: TSTR AUC on validation subjects",
                     k="rank k = {}", t="noise τ = {}", cur="SAIL-G (k = 8, τ = 0)", ch="chance"),
             fr=dict(x="Fuite : AUC de l'attaque d'appartenance la plus forte (0,5 = hasard)", y="Utilité : AUC TSTR sur les sujets de validation",
                     k="rang k = {}", t="bruit τ = {}", cur="SAIL-G (k = 8, τ = 0)", ch="hasard"))[lang]
    fig, ax = plt.subplots(figsize=(6.6,4.6))
    for k,pts in D.items():
        xs,ys=zip(*pts); ax.plot(xs,ys,"-",color=C[k],lw=2 if k==8 else 1.4,alpha=0.9,zorder=2)
        for t,(x,y) in zip(TAU,pts):
            ax.scatter(x,y,marker=MK[t],s=60,color=C[k],edgecolor="black",lw=0.6,zorder=3)
    r0=res[(res.k==8)&(res.tau==0)].iloc[0]
    ax.scatter(r0.FUITE,r0.UTILITE_TSTR,marker="D",s=150,facecolor="none",edgecolor="#d62728",lw=2,zorder=4)
    ax.annotate(L["cur"],(r0.FUITE,r0.UTILITE_TSTR),xytext=(-95,18),textcoords="offset points",fontsize=9,arrowprops=dict(arrowstyle="->",lw=0.8))
    ax.axvline(0.5,color="grey",ls=":",lw=1); ax.text(0.503,ax.get_ylim()[0]+0.005,L["ch"],color="grey",fontsize=8,rotation=90,va="bottom")
    for k in C: ax.plot([],[],"-",color=C[k],lw=2,label=L["k"].format(k))
    for t in TAU: ax.scatter([],[],marker=MK[t],color="white",edgecolor="black",label=L["t"].format(t))
    ax.legend(fontsize=8,ncol=2,loc="lower right",frameon=False)
    ax.set_xlabel(L["x"]); ax.set_ylabel(L["y"]); ax.set_xlim(0.49,1.0)
    ax.spines[["top","right"]].set_visible(False); ax.grid(alpha=0.25,lw=0.5)
    if lang=="fr":
        from matplotlib.ticker import FuncFormatter
        f=FuncFormatter(lambda v,p: f"{v:.2f}".replace(".",",")); ax.xaxis.set_major_formatter(f); ax.yaxis.set_major_formatter(f)
    sfx = "" if lang=="en" else "_fr"
    fig.savefig(os.path.join(OUTDIR,f"fig_privacy_tradeoff{sfx}.png"),bbox_inches="tight"); fig.savefig(os.path.join(OUTDIR,f"fig_privacy_tradeoff{sfx}.pdf"),bbox_inches="tight"); plt.close(fig)
