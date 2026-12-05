import sys, time
from ep12 import *
times=[float(x) for x in sys.argv[2].split(',')] if len(sys.argv)>2 else [ (a+b)/2 for a,b,_ in SHOTS]
cols=7; tw,th=270,480
rows=(len(times)+cols-1)//cols
sheet=Image.new('RGB',(cols*tw,rows*th))
t0=time.time()
for k,T in enumerate(times):
    c,s=render_frame(int(T*FPS))
    sheet.paste(Image.fromarray(s).resize((tw,th),Image.LANCZOS),((k%cols)*tw,(k//cols)*th))
print('per frame',(time.time()-t0)/len(times))
sheet.save(sys.argv[1])
