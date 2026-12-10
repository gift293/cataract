"""Class-specific CAM. No masks imposed on actual response. Demo weights are never clinical."""
import argparse
from datetime import datetime
from PIL import Image
from common import *
from dl import *

class CAM:
    def __init__(self,m,layer):
        self.m=m;self.a=None;self.h=layer.register_forward_hook(self.hook)
    def hook(self,mod,inp,out):self.a=out
    def close(self):self.h.remove()
    def __call__(self,x,method='gradcam++',target=None):
        self.m.zero_grad(set_to_none=True);logits=self.m(x.requires_grad_(True));probs=logits.detach().softmax(1);idx=int(probs.argmax(1)) if target is None else int(target)
        g=torch.autograd.grad(logits[0,idx],self.a)[0].detach();a=self.a.detach()
        if method=='gradcam':w=g.mean((2,3),keepdim=True)
        else:
            g2=g.square();g3=g2*g;den=2*g2+a.sum((2,3),keepdim=True)*g3;alpha=torch.where(den.abs()>1e-12,g2/torch.where(den.abs()>1e-12,den,torch.ones_like(den)),torch.zeros_like(g2));w=(alpha*g.relu()).sum((2,3),keepdim=True)
        cam=(w*a).sum(1)[0].relu().cpu().numpy();span=float(cam.max()-cam.min());cam=(cam-cam.min())/span if span>1e-12 else np.zeros_like(cam)
        return cam,idx,float(probs[0,idx])

def hotspot(cam,threshold=.55):
    mask=(cam>=threshold).astype(np.uint8)*255
    if not mask.any():return None,mask
    n,lab,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    if n<=1:return None,mask
    k=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]));x,y,w,h,area=map(int,stats[k]);fraction=area/cam.size
    if not .005<=fraction<=.65:return None,mask
    return (x,y,x+w,y+h),mask

def main(demo_default=False):
    p=argparse.ArgumentParser();p.add_argument('--demo',action='store_true',default=demo_default);p.add_argument('--count',type=int,default=5);p.add_argument('--method',choices=['gradcam','gradcam++'],default='gradcam++');p.add_argument('--threshold',type=float,default=.55);p.add_argument('--split',choices=['train','val','test','all'],default='test');a=p.parse_args();seed()
    if not 0<a.threshold<=1:raise ValueError('阈值不合法')
    if a.demo:
        weights=models.EfficientNet_B3_Weights.DEFAULT;m=models.efficientnet_b3(weights=weights);names=weights.meta['categories'];files=raw_files();out=OUTPUTS_DIR/'gradcam_demo'/datetime.now().strftime('%Y%m%d_%H%M%S');print('ImageNet演示：不是白内障定位或分级')
    else:
        ck=load_checkpoint(BEST_MODEL);s=splits(raw_files())
        if ck.get('split_hash')!=split_hash(s) or ck.get('class_names')!=CLASS_NAMES or ck.get('input_size')!=OUTPUT_SIZE:raise ValueError('四分类模型或划分不匹配')
        m=build_classifier(False,ck['arch']);m.load_state_dict(ck['model_state_dict']);names=CLASS_NAMES
        manifest=read_csv(ROI_MANIFEST);files={r['roi_filename']:ROI_DIR/r['roi_filename'] for r in manifest if r['split_hash']==split_hash(s) and (a.split=='all' or r['split']==a.split)};out=GRADCAM_DIR/datetime.now().strftime('%Y%m%d_%H%M%S')
    if not files:raise ValueError('没有可处理图片')
    m=m.to(DEVICE).eval();layer=m.features[-1] if hasattr(m,'features') else m.layer4[-1];engine=CAM(m,layer);selected=sorted(files)
    if a.count:selected=[selected[i] for i in np.linspace(0,len(selected)-1,min(a.count,len(selected)),dtype=int)]
    rows=[]
    try:
        for n in selected:
            original=read_image(files[n]);h,w=original.shape[:2];x=transform()(Image.fromarray(cv2.cvtColor(original,cv2.COLOR_BGR2RGB))).unsqueeze(0).to(DEVICE);cam,idx,confidence=engine(x,a.method);raw=cam.copy();cam=cv2.resize(cam,(w,h));heat=cv2.applyColorMap(np.uint8(np.clip(cam,0,1)*255),cv2.COLORMAP_JET);overlay=cv2.addWeighted(original,.65,heat,.35,0);box,mask=hotspot(cam,a.threshold);base=roi_name(n);boxed=draw_box(overlay,box,label='CAM hotspot - NOT lens boundary')
            for sub,img in [('original',original),('heatmap',heat),('overlay',overlay),('mask',mask),('hotspot',boxed)]:save_image(out/sub/base,img)
            thumbs=[cv2.resize(z,(300,300)) for z in (original,heat,overlay,boxed)];save_image(out/'compare'/base,np.hstack(thumbs));npfile=(out/'cam_values'/base).with_suffix('.npz');npfile.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(npfile,cam_native=raw,cam_image=cam)
            if box:save_image(out/'hotspot_crop'/base,original[box[1]:box[3],box[0]:box[2]])
            rows.append(dict(filename=n,mode='ImageNet_demo' if a.demo else 'cataract_research',method=a.method,pred_class=names[idx],confidence=confidence,hotspot=str(box),threshold=a.threshold));print(rows[-1],flush=True)
    finally:engine.close()
    write_csv(out/'results.csv',rows,list(rows[0]));print('输出:',out)
if __name__=='__main__':main()
