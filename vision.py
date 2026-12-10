"""Classical candidate generation, not a medically validated detector."""
import cv2,numpy as np,math

def classical(im):
    h,w=im.shape[:2]; scale=min(1.,600/max(h,w)); a=cv2.resize(im,(round(w*scale),round(h*scale))) if scale<1 else im
    H,W=a.shape[:2]; d=min(H,W)
    if d<40:return None,0.
    gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    g=cv2.GaussianBlur(cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(gray),(5,5),0)
    edges=cv2.Canny(g,40,100); dist=cv2.distanceTransform(255-edges,cv2.DIST_L2,3)
    candidates=[]
    circles=cv2.HoughCircles(g,cv2.HOUGH_GRADIENT,1.2,d*.18,param1=100,param2=28,minRadius=max(5,int(d*.12)),maxRadius=int(d*.48))
    if circles is not None:
        candidates.extend((float(x),float(y),float(r),float(r),0.,'hough') for x,y,r in circles[0])
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    for c in contours:
        if len(c)<25:continue
        (x,y),(aa,bb),ang=cv2.fitEllipse(c); rx,ry=aa/2,bb/2
        if min(rx,ry)<d*.10 or max(rx,ry)>d*.55 or min(rx,ry)/max(rx,ry)<.50:continue
        candidates.append((x,y,rx,ry,math.radians(ang),'ellipse'))
    ranked=[]; t=np.linspace(0,2*np.pi,120,endpoint=False)
    for x,y,rx,ry,ang,kind in candidates:
        xx=x+rx*np.cos(t)*np.cos(ang)-ry*np.sin(t)*np.sin(ang); yy=y+rx*np.cos(t)*np.sin(ang)+ry*np.sin(t)*np.cos(ang)
        if xx.min()<0 or yy.min()<0 or xx.max()>=W or yy.max()>=H:continue
        support=float(np.mean(dist[np.rint(yy).astype(int).clip(0,H-1),np.rint(xx).astype(int).clip(0,W-1)]<=2.5))
        center=max(0.,1.-math.hypot((x-W/2)/(W/2),(y-H/2)/(H/2)))
        score=.75*support+.25*center
        box=(max(0,int(np.floor(xx.min()*w/W))),max(0,int(np.floor(yy.min()*h/H))),min(w,int(np.ceil((xx.max()+1)*w/W))),min(h,int(np.ceil((yy.max()+1)*h/H))))
        ranked.append((score,box))
    if not ranked:return None,0.
    score,box=max(ranked); return box,score
