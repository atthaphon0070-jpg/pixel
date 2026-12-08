import sys, time
from PIL import Image
import scenes
ts=[float(x) for x in sys.argv[2].split(',')]
ims=[]
t0=time.time()
for t in ts:
    ims.append(scenes.frame_at(t))
print('avg s/frame',(time.time()-t0)/len(ts))
cols=6; rows=(len(ims)+cols-1)//cols
sheet=Image.new('RGB',(cols*360*1,rows*640),(0,0,0))
for i,im in enumerate(ims): sheet.paste(im,((i%cols)*360,(i//cols)*640))
sheet.save(sys.argv[1])
