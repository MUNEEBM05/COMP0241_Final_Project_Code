import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
C={"col":"#257de0","gmm":"#f47230","sel":"#00b894"}
TXT="#191919"; SEC="#666666"; GRID="#e6e6e6"
rows=[("Lab + Otsu",.71,"col",False),("GMM + RANSAC",.65,"gmm",False),("GMM + texture",.74,"gmm",False),
("SLIC + forest*",.43,"sel",True),("Rim-edge pick",.815,"sel",False),("Per-image GMM",.64,"gmm",False),
("HSV/Lab/YCrCb Otsu",.715,"col",False),("YCrCb + GrabCut",.82,"col",False)]
n=len(rows)
fig,ax=plt.subplots(figsize=(4.6,2.15),dpi=300)
for i,(l,v,f,sub) in enumerate(rows):
    y=n-1-i
    ax.barh(y,v,height=.68,color=C[f],hatch="////" if sub else None,edgecolor="white",linewidth=0)
    ax.text(v+.015,y,f"{v:.2f}",va="center",fontsize=9,color=TXT)
ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1],fontsize=9.5,color=TXT)
ax.set_xlim(0,1); ax.set_ylim(-.6,n-.4); ax.set_xticks([0,.5,1]); ax.tick_params(axis="x",labelsize=9,colors=SEC); ax.tick_params(axis="y",length=0)
ax.set_xlabel("Mean IoU",fontsize=9.5,color=TXT,labelpad=1)
ax.grid(axis="x",color=GRID,lw=.6); ax.set_axisbelow(True)
for s in ["top","right","left"]: ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
plt.subplots_adjust(left=.31,right=.97,top=.99,bottom=.19)
fig.savefig("fig_1a_history.png",dpi=300)
