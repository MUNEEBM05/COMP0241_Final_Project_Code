import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
A=Image.open('inputs/fig_1a.jpg').convert('RGB')
B=Image.open('inputs/fig_1b.jpg').convert('RGB')
earth=[A.crop((640*c,30,640*c+640,400)) for c in range(4)]+[B.crop((1280,34+30,1920,434))]
sun=[A.crop((640*c,430,640*c+640,800)) for c in range(4)]+[B.crop((1280,478+30,1920,878))]
tE=["Input: Easy/000016","Method 1 (IoU 0.936)","Method 2 (IoU 0.924)","Method 3 (IoU 0.979)","Combined (IoU 0.993)"]
tS=["Input: our Sun photo","Method 1","Method 2","Method 3","Combined"]
fig,axs=plt.subplots(2,5,figsize=(10,3.05),dpi=300)
for r,(ims,ts) in enumerate([(earth,tE),(sun,tS)]):
    for c in range(5):
        ax=axs[r,c]; ax.imshow(ims[c]); ax.set_title(ts[c],fontsize=7,color="#191919",pad=2.5,fontweight="bold" if c==4 else None); ax.axis("off")
plt.subplots_adjust(left=.003,right=.997,top=.94,bottom=.005,wspace=.025,hspace=.14)
fig.savefig('fig_1_all_methods.jpg',dpi=300,pil_kwargs={"quality":88})
