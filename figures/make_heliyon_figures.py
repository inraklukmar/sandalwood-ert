"""Heliyon-spec figures: Liberation Sans (Arial-metric), final-size layout (<=7 in wide), 600 dpi TIFF/PNG + vector PDF."""
import json, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from scipy import stats
from PIL import Image
OUT=os.path.abspath("out"); DPI=600; os.makedirs(OUT,exist_ok=True)
plt.rcParams.update({"font.family":"Liberation Sans","font.size":8,"axes.titlesize":8,"axes.labelsize":8,
 "xtick.labelsize":7,"ytick.labelsize":7,"legend.fontsize":7,"axes.linewidth":0.7,"pdf.fonttype":42,"mathtext.fontset":"custom",
 "mathtext.rm":"Liberation Sans","mathtext.it":"Liberation Sans:italic","mathtext.bf":"Liberation Sans:bold"})
def save(fig,name,**kw):
    fig.savefig(f"{OUT}/{name}.pdf",**kw)
    fig.savefig(f"{OUT}/{name}.png",dpi=DPI,**kw)
    Image.open(f"{OUT}/{name}.png").convert("RGB").save(f"{OUT}/{name}.tif",compression="tiff_lzw",dpi=(DPI,DPI))
    plt.close(fig); print(name, Image.open(f"{OUT}/{name}.png").size)

# ---------------- Fig 1 overview
def fig1():
    fig,ax=plt.subplots(figsize=(7.0,4.6)); ax.set_xlim(-1,101); ax.set_ylim(0,68); ax.axis("off")
    def box(x,y,w,h,title,body,fc):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.2",fc=fc,ec="#333",lw=0.8))
        ax.text(x+w/2,y+h-2.2,title,ha="center",va="top",fontsize=8.5,fontweight="bold")
        ax.text(x+w/2,y+h-7.2,body,ha="center",va="top",fontsize=7.5,linespacing=1.35)
    def arrow(x1,y1,x2,y2): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=10,lw=1.0,color="#333"))
    W,H=28.5,26; gx=6; xs=[0.5,0.5+W+gx,0.5+2*(W+gx)]; ytop=40; ybot=2
    box(xs[0],ytop,W,H,"A. Calibrate","Real resistivity from\n26 field-surveyed\nsandalwood trees\n\nSapwood and heartwood\nvalues drawn from\nfitted distributions","#e8f0fb")
    box(xs[1],ytop,W,H,"B. Simulate","Finite-element model of\na 12-electrode ring\n108 measurements\n\n1,600 training stems\n80 held-out test stems","#e8f0fb")
    box(xs[2],ytop,W,H,"C. Reconstruct","U-Net network\n(106,281 parameters)\nversus\nclassical ring inversion\n(K = 6 rings; K = 12\nin an ablation)","#e8f0fb")
    box(xs[2],ybot,W,H,"D. Test on synthetic","U-Net outlines heartwood\nbetter: Dice 0.740 vs 0.600\nPixel MAE 42.4 vs 46.5 Ω·m\n(per-sample MAE p = 0.26)","#e9f6e9")
    box(xs[1],ybot,W,H,"E. Test on real logs","48 destructively\nvalidated sandalwood logs\nHeartwood-free logs cleared:\nnative 0 of 11, classical 0 of 9,\nU-Net 3 of 9 (zero-shot)","#fdeeea")
    box(xs[0],ybot,W,H,"F. Take-away","No method reliably clears\nheartwood-free logs.\nTrunk size alone beats the\nU-Net (MAE 1.13 vs 1.86 cm)\n\nNext: fine-tune on real data,\nvalidate on living trees","#fff6dc")
    ym=ytop+H/2; arrow(xs[0]+W+0.8,ym,xs[1]-0.8,ym); arrow(xs[1]+W+0.8,ym,xs[2]-0.8,ym)
    arrow(xs[2]+W/2,ytop-0.8,xs[2]+W/2,ybot+H+0.8); ym2=ybot+H/2
    arrow(xs[2]-0.8,ym2,xs[1]+W+0.8,ym2); arrow(xs[1]-0.8,ym2,xs[0]+W+0.8,ym2)
    save(fig,"Fig1_overview",bbox_inches="tight",facecolor="white")

# ---------------- Fig 2 architecture
def fig2():
    fig,ax=plt.subplots(figsize=(7.0,3.9)); ax.set_xlim(0,14.3); ax.set_ylim(0,8.9); ax.axis("off")
    EC,BC,DC,GC="#2b5d8a","#b0650f","#2e7d32","#444444"; EF,BF,DF,GF="#d8e8f7","#fde1c6","#dcefdc","#eeeeee"
    w,h=1.9,1.25
    pos={"in":(0.1,6.4),"e1":(2.6,6.4),"e2":(4.4,3.9),"b":(6.25,1.4),"d1":(8.1,3.9),"d2":(9.9,6.4),"d3":(12.2,6.4)}
    def box(k,t,sub,ec,fc,ww=w,hh=h):
        x,y=pos[k]; ax.add_patch(FancyBboxPatch((x,y),ww,hh,boxstyle="round,pad=0.02,rounding_size=0.12",fc=fc,ec=ec,lw=1.1))
        ax.text(x+ww/2,y+hh/2+0.17,t,ha="center",va="center",fontsize=8,fontweight="bold"); ax.text(x+ww/2,y+hh/2-0.25,sub,ha="center",va="center",fontsize=7.5)
    box("in","Input","1×32×32",GC,GF,1.7); box("e1","Enc1","16×32×32",EC,EF); box("e2","Enc2","32×16×16",EC,EF)
    box("b","Bottleneck","64×8×8",BC,BF); box("d1","Dec1","32×16×16",DC,DF); box("d2","Dec2","16×32×32",DC,DF)
    box("d3","Dec3 + head","1×64×64",GC,GF,2.0)
    def arr(p,q,c,txt=None,ls="-",rad=0,off=(0,0),ha="center"):
        ax.add_patch(FancyArrowPatch(p,q,arrowstyle="-|>",mutation_scale=9,lw=1.1,color=c,ls=ls,connectionstyle=f"arc3,rad={rad}",shrinkA=0,shrinkB=0))
        if txt: ax.text((p[0]+q[0])/2+off[0],(p[1]+q[1])/2+off[1],txt,fontsize=7,color=c,ha=ha,va="center")
    cy=lambda k:pos[k][1]+h/2
    arr((1.8,cy("in")),(2.6,cy("e1")),GC)
    arr((pos["e1"][0]+w/2,pos["e1"][1]),(pos["e2"][0]+w/2,pos["e2"][1]+h),EC,"MaxPool 2×2",off=(-0.15,0),ha="right")
    arr((pos["e2"][0]+w/2,pos["e2"][1]),(pos["b"][0]+w/2,pos["b"][1]+h),EC,"MaxPool 2×2",off=(-0.15,0),ha="right")
    arr((pos["b"][0]+w/2,pos["b"][1]+h),(pos["d1"][0]+w/2,pos["d1"][1]),BC,"Up-conv 2×2",off=(0.15,0),ha="left")
    arr((pos["d1"][0]+w/2,pos["d1"][1]+h),(pos["d2"][0]+w/2,pos["d2"][1]),DC,"Up-conv 2×2",off=(0.15,0),ha="left")
    arr((pos["d2"][0]+w,cy("d2")),(pos["d3"][0],cy("d3")),DC)
    # skip connections
    xa=pos["e1"][0]+w/2+0.4; xb=pos["d2"][0]+w/2-0.4; yt=pos["e1"][1]+h
    ax.plot([xa,xa,xb],[yt,8.0,8.0],color="#7b2d8e",ls="--",lw=1.1); arr((xb,8.0),(xb,yt),"#7b2d8e",ls="--")
    ax.text((xa+xb)/2,8.38,"Skip connection: concatenate (Enc1 and up-sampled Dec1)",ha="center",fontsize=7,color="#7b2d8e")
    arr((pos["e2"][0]+w,cy("e2")),(pos["d1"][0],cy("d1")),"#7b2d8e",ls="--")
    ax.text((pos["e2"][0]+w+pos["d1"][0])/2,cy("e2")+0.5,"Skip connection:\nconcatenate",ha="center",fontsize=7,color="#7b2d8e",va="center")
    ax.text(0.1,1.6,"Boxes: channels × height × width\nBlocks use 3×3 convolutions with ReLU.\nUp-conv: transposed convolution, stride 2.\nSkip ablation removes both concatenations.",fontsize=7,va="center",color="#222")
    ax.legend(handles=[Patch(fc=EF,ec=EC,label="Encoder"),Patch(fc=BF,ec=BC,label="Bottleneck"),Patch(fc=DF,ec=DC,label="Decoder"),Patch(fc=GF,ec=GC,label="Input / output")],
              loc="lower right",frameon=False,ncol=2,fontsize=7,bbox_to_anchor=(1.0,0.0))
    save(fig,"Fig2_architecture",bbox_inches="tight",facecolor="white")

# ---------------- Figs 3-6 synthetic benchmark
def figs36():
    os.chdir("../synthetic_benchmark")
    d=np.load("eval_results_large.npz"); gt,unet_f,cls_f,mask,hw_mask,r_hw=d["gt_field"],d["unet_field"],d["classical_field"],d["mask"],d["hw_mask"],d["r_hw"]
    S=json.load(open("eval_summary_large.json")); colors=["#4C72B0","#DD8452","#55A868"]
    hw_idx=np.where(r_hw>0)[0]; no_idx=np.where(r_hw==0)[0]; ex=list(hw_idx[:3])+list(no_idx[:1])
    fig,axes=plt.subplots(len(ex),3,figsize=(6.4,2.05*len(ex)))
    for row,i in enumerate(ex):
        vmin=np.nanmin(gt[i][mask[i]]); vmax=np.nanmax(gt[i][mask[i]])
        F=[(np.where(mask[i],gt[i],np.nan),"Ground truth"),(np.where(mask[i],cls_f[i],np.nan),"Classical (ring LM, K = 6)"),(np.where(mask[i],unet_f[i],np.nan),"U-Net")]
        for col,(f,t) in enumerate(F):
            ax=axes[row,col]; im=ax.imshow(f,cmap="viridis",vmin=vmin,vmax=vmax,origin="lower")
            if hw_mask[i].any(): ax.contour(hw_mask[i],levels=[0.5],colors="red",linewidths=1.0)
            ax.set_title(t+(f"\n(sample {i}, $r_{{hw}}$ = {r_hw[i]:.2f} cm)" if col==0 else ""),fontsize=7.5)
            ax.set_xticks([]); ax.set_yticks([])
            if col==2: cb=plt.colorbar(im,ax=ax,fraction=0.046,pad=0.04); cb.set_label("Resistivity (Ω·m)",fontsize=7); cb.ax.tick_params(labelsize=6.5)
    fig.tight_layout(); save(fig,"Fig3_reconstruction_examples",bbox_inches="tight",facecolor="white")
    fig,axes=plt.subplots(1,4,figsize=(7.0,2.5))
    M=[("mae","Pixel MAE (Ω·m)\nlower is better"),("r2","Pixel $R^2$ (pooled)\nhigher is better"),("dice","Heartwood Dice\nhigher is better"),("iou","Heartwood IoU\nhigher is better")]
    for ax,(k,t) in zip(axes,M):
        vals=[S["unet_main"][k],S["classical6"][k]]; bars=ax.bar(["U-Net","Classical\n(K = 6)"],vals,color=colors[:2],width=0.65)
        ax.set_title(t,fontsize=7.5)
        for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v,f"{v:.3f}" if abs(v)<10 else f"{v:.1f}",ha="center",va="bottom" if v>=0 else "top",fontsize=7)
        ax.set_ylim(0,max(vals)*1.18); ax.spines[["top","right"]].set_visible(False)
        if k=="r2": ax.axhline(0,color="gray",lw=0.7)
    fig.tight_layout(); save(fig,"Fig4_metrics_comparison",bbox_inches="tight",facecolor="white")
    fig,ax=plt.subplots(figsize=(3.6,2.6)); Rt=json.load(open("eval_sw.json"))["timing"]
    times=[Rt["unet_batch_ms_per_sample"],Rt["classical6_s_mean"]*1e3,Rt["classical12_s_mean"]*1e3]
    bars=ax.bar(["U-Net","Classical\n(K = 6)","Classical\n(K = 12)"],times,color=["#4C72B0","#DD8452","#C44E52"],width=0.65)
    ax.set_yscale("log"); ax.set_ylabel("Time per sample (ms, log scale)"); ax.spines[["top","right"]].set_visible(False)
    for b,v in zip(bars,times): ax.text(b.get_x()+b.get_width()/2,v*1.12,f"{v:,.1f} ms",ha="center",va="bottom",fontsize=7)
    ax.set_ylim(1,max(times)*6); fig.tight_layout(); save(fig,"Fig5_time_comparison",bbox_inches="tight",facecolor="white")
    def panel(ax,title,gl,mae,r2,dice):
        axr=ax.twinx(); x=np.arange(3); w=0.35
        ax.bar([-w/2,w/2],mae,w,color=colors[:2]); axr.bar([1-w/2,1+w/2],r2,w,color=colors[:2]); axr.bar([2-w/2,2+w/2],dice,w,color=colors[:2])
        for xi,v in zip([-w/2,w/2],mae): ax.text(xi,v,f"{v:.1f}",ha="center",va="bottom",fontsize=6.5,rotation=90)
        for xi,v in zip([1-w/2,1+w/2],r2): axr.text(xi,v,f"{v:.3f}",ha="center",va="bottom" if v>=0 else "top",fontsize=6.5,rotation=90)
        for xi,v in zip([2-w/2,2+w/2],dice): axr.text(xi,v,f"{v:.3f}",ha="center",va="bottom",fontsize=6.5,rotation=90)
        axr.axhline(0,color="gray",lw=0.6); ax.set_xticks(x); ax.set_xticklabels(["MAE","$R^2$","Dice"],fontsize=7)
        ax.set_ylabel("MAE (Ω·m)",fontsize=7); axr.set_ylabel("$R^2$ / Dice",fontsize=7)
        ax.set_ylim(0,max(max(mae),1)*1.45); axr.set_ylim(min(0,min(r2+dice))*1.3,max(r2+dice)*1.45); ax.set_title(title,fontsize=7.5)
        ax.legend(handles=[Patch(color=colors[0],label=gl[0]),Patch(color=colors[1],label=gl[1])],fontsize=6.5,loc="upper center",bbox_to_anchor=(0.5,-0.12),ncol=1,frameon=False)
    fig,axes=plt.subplots(1,3,figsize=(7.0,3.0)); ra=S["ring_count_ablation"]
    panel(axes[0],f"Skip-connection ablation\n(N = {S['N']})",["With skip (main)","No skip (ablation)"],(S["unet_main"]["mae"],S["unet_noskip"]["mae"]),(S["unet_main"]["r2"],S["unet_noskip"]["r2"]),(S["unet_main"]["dice"],S["unet_noskip"]["dice"]))
    panel(axes[1],f"Classical ring-count ablation\n(subset n = {ra['n']})",["K = 6 rings (main)","K = 12 rings (ablation)"],(ra["classical_k6"]["mae"],ra["classical_k12"]["mae"]),(ra["classical_k6"]["r2"],ra["classical_k12"]["r2"]),(ra["classical_k6"]["dice"],ra["classical_k12"]["dice"]))
    panel(axes[2],f"U-Net vs. finer classical\n(same subset, n = {ra['n']})",["U-Net","Classical K = 12"],(ra["unet"]["mae"],ra["classical_k12"]["mae"]),(ra["unet"]["r2"],ra["classical_k12"]["r2"]),(ra["unet"]["dice"],ra["classical_k12"]["dice"]))
    fig.tight_layout(); save(fig,"Fig6_ablation_studies",bbox_inches="tight",facecolor="white")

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
for f in (fig1,fig2,figs36,figs78): f()
