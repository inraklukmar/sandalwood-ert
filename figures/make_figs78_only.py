"""Heliyon-spec figures: Liberation Sans (Arial-metric), final-size layout (<=7 in wide), 600 dpi TIFF/PNG + vector PDF."""
import json, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from scipy import stats
from PIL import Image
OUT=os.path.abspath("out"); DPI=600; os.makedirs(OUT,exist_ok=True)
plt.rcParams.update({"font.family":["Liberation Sans","Arial","DejaVu Sans"],"font.size":8,"axes.titlesize":8,"axes.labelsize":8,
 "xtick.labelsize":7,"ytick.labelsize":7,"legend.fontsize":7,"axes.linewidth":0.7,"pdf.fonttype":42,"mathtext.fontset":"dejavusans"})
def save(fig,name,**kw):
    fig.savefig(f"{OUT}/{name}.pdf",**kw)
    fig.savefig(f"{OUT}/{name}.png",dpi=DPI,**kw)
    Image.open(f"{OUT}/{name}.png").convert("RGB").save(f"{OUT}/{name}.tif",compression="tiff_lzw",dpi=(DPI,DPI))
    plt.close(fig); print(name, Image.open(f"{OUT}/{name}.png").size)

# ---------------- Figs 7-8 real logs
def figs78():
    os.chdir("../real_log_analysis"); R=json.load(open("results.json")); U=pd.read_csv("per_log.csv")
    C={"native":"#1b6ca8","unet":"#d1495b","classical":"#2a9d8f"}; NM={"native":"Instrument (native mesh)","unet":"U-Net (zero-shot)","classical":"Ring inversion (6 rings)"}
    fig,axs=plt.subplots(1,3,figsize=(7.0,2.7),sharey=True,sharex=True)
    for a,k in zip(axs,["native","unet","classical"]):
        d=U["d_"+k]; ok=~d.isna(); p=U.status=="present"
        a.scatter(U.real_hw[ok&p],d[ok&p],s=14,c=C[k],alpha=.85,label="Heartwood present"); a.scatter(U.real_hw[ok&~p],d[ok&~p],s=18,marker="x",c="k",lw=0.9,label="No heartwood")
        a.plot([0,9],[0,9],"k:",lw=.8); a.set_xlim(-.3,8); a.set_ylim(-.3,12.5); s=R["main"][k]
        a.set_title(f"{NM[k]}\n$r$ = {s['diam']['r']:.2f}, bias {s['diam']['bias']:+.1f} cm",fontsize=7.5); a.set_xlabel("Measured diameter (cm)"); a.spines[["top","right"]].set_visible(False)
    axs[0].set_ylabel("ERT heartwood diameter (cm)"); axs[0].legend(fontsize=6.5,frameon=False,loc="upper left"); fig.tight_layout()
    save(fig,"Fig7_real_logs_scatter",bbox_inches="tight",facecolor="white")
    YY,XX=np.mgrid[0:64,0:64]; RN=np.hypot(YY-31.5,XX-31.5)/31.5; INSIDE=RN<=1.0
    G=pd.read_csv("per_log.csv"); st_all=[l for l in json.load(open("results.json"))]  # placeholder
    import openpyxl
    ws=openpyxl.load_workbook("gt.xlsx",data_only=True)["Sandalwood Log Data"]; stamps=[r[2] for r in list(ws.iter_rows(values_only=True))[2:] if r[0] is not None and r[2] and r[2]!="20260916_065133"]
    xs,ys=[],[]
    for st in stamps:
        f=np.load(f"out/{st}_native.npy").astype(float); v=INSIDE&~np.isnan(f)&(f>0); xs.append(RN[v]); ys.append(np.log(f[v]))
    xs=np.concatenate(xs); ys=np.concatenate(ys); s=stats.linregress(xs,ys); print("pooled slope",s.slope,"n_logs",len(stamps))
    fig,ax=plt.subplots(figsize=(4.4,3.2)); hb=ax.hexbin(xs,ys,gridsize=40,bins="log",mincnt=1,cmap="viridis",linewidths=0.2)
    ax.plot([0,1],[s.intercept,s.intercept+s.slope],color="#d1495b",lw=1.6)
    ax.set_xlabel("Normalized radius (0 = pith, 1 = surface)"); ax.set_ylabel("ln resistivity (Ω·m)"); cb=fig.colorbar(hb,ax=ax); cb.set_label("Pixels (log scale)",fontsize=7); cb.ax.tick_params(labelsize=6.5)
    ax.set_title(f"Pooled slope = {s.slope:.2f} (n = {len(stamps)} logs)",fontsize=8); fig.tight_layout(); save(fig,"Fig8_radial_trend",bbox_inches="tight",facecolor="white")
figs78()
