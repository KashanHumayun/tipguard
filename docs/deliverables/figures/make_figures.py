import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
M="/Users/kashanhumayun/Documents/tipguard-research/results/metrics/"
OUT=os.path.dirname(os.path.abspath(__file__))
L=lambda f: json.load(open(M+f))
# Okabe-Ito colour-blind-safe
C=dict(blue="#0072B2",orange="#E69F00",green="#009E73",verm="#D55E00",purple="#CC79A7",sky="#56B4E9",grey="#999999",ink="#222222")
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#555","axes.labelcolor":C["ink"],"xtick.color":C["ink"],"ytick.color":C["ink"],"axes.grid":False,"font.family":"DejaVu Sans"})
def save(fig,n): fig.savefig(f"{OUT}/{n}.png",dpi=200,bbox_inches="tight",facecolor="white"); plt.close(fig)
sets=["synthB","synthD","synthE"]

# Fig1
d=L("exp22_a12_latency_decomp.json")
parts=[("contrib_valid_invisible","valid, onset not yet visible",C["sky"]),
("contrib_valid_post_observable","valid, delay after becoming observable",C["blue"]),
("contrib_missed_observable","missed although physically observable",C["verm"]),
("contrib_missed_unobservable","missed, unobservable",C["grey"]),
("contrib_premature","premature alarm",C["orange"])]
rows=[f"{s}/{k}" for s in sets for k in ("bagD","Fusion")]
fig,ax=plt.subplots(figsize=(7.2,3.9))
ys=[];y=0
for i,r in enumerate(rows):
    ys.append(y); y+= 1 if i%2==0 else 1.5
ys=[y_ for y_ in ys]
left=[0]*len(rows)
for key,lab,col in parts:
    v=[d[r][key] for r in rows]
    ax.barh(ys,v,left=left,color=col,edgecolor="white",linewidth=1.5,height=0.8,label=lab)
    left=[a+b for a,b in zip(left,v)]
for yy,r,t in zip(ys,rows,left):
    ax.text(t+2,yy,f"{d[r]['mean']:.0f}",va="center",fontsize=9)
ax.set_yticks(ys); ax.set_yticklabels([r.replace("/",": ") for r in rows]); ax.invert_yaxis()
ax.set_xlabel("Mean detection latency contribution (scan lines)")
ax.set_title("Where the remaining latency goes",loc="left",fontsize=11,fontweight="bold")
ax.legend(frameon=False,fontsize=8,loc="upper center",bbox_to_anchor=(0.5,-0.2),ncol=2)
save(fig,"fig1_latency_decomposition")

# Fig2
m=L("exp22_a12_missed.json")
cls={"1":"blunting","2":"fracture","3":"double tip","4":"debris"}
cc=[C["blue"],C["orange"],C["verm"],C["grey"]]
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,3.3),gridspec_kw=dict(width_ratios=[1.1,1]))
left=[0]*3
for (k,n),col in zip(cls.items(),cc):
    v=[100*m[s]["by_class"].get(k,0)/m[s]["n_missed_observable"] for s in sets]
    a.barh(range(3),v,left=left,color=col,edgecolor="white",linewidth=1.5,label=n,height=0.6)
    left=[x+y for x,y in zip(left,v)]
a.set_yticks(range(3)); a.set_yticklabels([f"{s}\n(n={m[s]['n_missed_observable']})" for s in sets]); a.invert_yaxis()
a.set_xlabel("Share of missed-but-observable scans (%)"); a.set_title("Class composition",loc="left",fontsize=10,fontweight="bold")
a.legend(frameon=False,fontsize=8,loc="upper center",bbox_to_anchor=(0.5,-0.25),ncol=4,columnspacing=0.8,handlelength=1)
import numpy as np
x=np.arange(3); w=0.36
lo=[100*m[s]["frac_peak_lt_0p1"] for s in sets]; hi=[100*m[s]["frac_peak_ge_half_tau"] for s in sets]
b1=b.bar(x-w/2,lo,w,color=C["verm"],edgecolor="white",label="peak p < 0.1 (no evidence)")
b2=b.bar(x+w/2,hi,w,color=C["blue"],edgecolor="white",label="peak p ≥ τ/2 (near miss)")
for bars in (b1,b2):
    for r in bars: b.text(r.get_x()+r.get_width()/2,r.get_height()+1,f"{r.get_height():.0f}",ha="center",fontsize=8)
b.set_xticks(x); b.set_xticklabels(sets); b.set_ylim(0,75)
b.set_ylabel("Missed-observable scans (%)"); b.set_title("Peak degradation probability",loc="left",fontsize=10,fontweight="bold")
b.legend(frameon=False,fontsize=8,loc="upper center",bbox_to_anchor=(0.5,-0.15))
fig.suptitle("Missed-but-observable scans carry little evidence",x=0.01,ha="left",fontsize=11,fontweight="bold",y=1.02)
fig.tight_layout(); save(fig,"fig2_missed_observable_evidence")

# Fig3
ib=L("exp22_math_info_budget.json"); cv=ib["curve"]
xs=sorted(cv,key=float); xv=[float(k) for k in xs]
fig,ax=plt.subplots(figsize=(6.2,3.8))
ax.plot(xv,[cv[k]["as_is"]["mean"] for k in xs],"o-",color=C["blue"],lw=2,ms=5,label="observed, as is")
ax.plot(xv,[cv[k]["premature_removed"]["mean"] for k in xs],"s--",color=C["orange"],lw=2,ms=5,label="observed, premature alarms removed")
ax.axhline(ib["predicted_delay"],color=C["verm"],lw=1.5,ls=":")
ax.text(xv[-1],ib["predicted_delay"]+3,f"information-budget prediction {ib['predicted_delay']:.0f} lines",color=C["ink"],ha="right",fontsize=8.5)
ax.set_xlabel("Evidence strength after the tip change becomes observable (× measured)")
ax.set_ylabel("Mean detection latency (scan lines)")
ax.set_title("Information budget: predicted vs observed latency",loc="left",fontsize=11,fontweight="bold")
ax.legend(frameon=False,fontsize=8.5,loc="upper right",bbox_to_anchor=(1,0.62))
fig.tight_layout(); save(fig,"fig3_information_budget")

# Fig4
cs=L("exp22_a12_calib_stability.json")
dets=list(cs.keys()); cols=[C["blue"],C["orange"],C["green"],C["purple"]]
fig,ax=plt.subplots(figsize=(7.2,3.7)); w=0.2
for i,(dt,col) in enumerate(zip(dets,cols)):
    v=[100*cs[dt][s]["far_mean"] for s in sets]; p=[100*cs[dt][s]["far_p90"] for s in sets]
    xx=np.arange(3)+(i-1.5)*w
    ax.bar(xx,v,w*0.9,color=col,edgecolor="white",label=dt)
    ax.plot(xx,p,"_",color=C["ink"],ms=9,mew=1.5,label="90th percentile" if i==0 else None)
th=3/41*100
ax.axhline(th,color=C["verm"],lw=1.5); ax.axhline(5,color=C["grey"],lw=1.2,ls="--")
ax.text(2.55,th+0.4,f"theory (k+1)/(n+1) = 3/41 = {th:.2f}%",ha="right",fontsize=8.5,color=C["verm"])
ax.text(2.55,5-1.1,"nominal 5%",ha="right",fontsize=8.5,color="#555")
ax.set_xticks(range(3)); ax.set_xticklabels(sets); ax.set_xlim(-0.5,2.6)
ax.set_ylabel("Held-out false-alarm rate (%)")
ax.set_xlabel("Development set (40-clean-scan calibration, repeated resampling)")
ax.set_title("Official 5% calibration ⇒ 7.3% expected false-alarm rate",loc="left",fontsize=11,fontweight="bold")
ax.legend(frameon=False,fontsize=8,ncol=5,loc="upper center",bbox_to_anchor=(0.5,-0.28))
fig.tight_layout(); save(fig,"fig4_calibration_far")
