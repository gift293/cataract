import argparse
import torch
from torch.utils.data import Dataset,DataLoader
from torchvision.transforms.functional import to_tensor
from common import *
from dl import *
class Lens(Dataset):
    def __init__(self,files,boxes,names):self.files,self.boxes,self.names=files,boxes,names
    def __len__(self):return len(self.names)
    def __getitem__(self,i):
        n=self.names[i];im=read_image(self.files[n]);return to_tensor(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)),{'boxes':torch.tensor([self.boxes[n]],dtype=torch.float32),'labels':torch.tensor([1])},n

def collate(batch):return tuple(zip(*batch))
@torch.no_grad()
def evaluate(m,loader):
    m.eval();rows=[]
    for ims,targets,names in loader:
        for p,t,n in zip(m([im.to(DEVICE) for im in ims]),targets,names):
            box=p['boxes'][0].cpu().tolist() if len(p['boxes']) else None;score=float(p['scores'][0]) if box else 0.
            rows.append({'filename':n,'score':score,'iou':iou(box,t['boxes'][0].tolist()),'prediction':str(box)})
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=15);args=p.parse_args()
    if args.epochs < 1:p.error('epochs 必须大于0')
    seed()
    files=raw_files();s=splits(files);boxes=load_boxes(files)
    groups={k:[n for n in boxes if s[patient_id(n)]==k] for k in ('train','val')}
    if len(groups['train'])<10 or len({patient_id(n) for n in groups['train']})<5 or len({patient_id(n) for n in groups['val']})<2:raise ValueError('至少10张训练标注、5位训练患者及2位验证患者；正式实验建议约100张多样化标注。')
    print('训练/验证:',{k:len(v) for k,v in groups.items()},'设备:',DEVICE,flush=True)
    loaders={k:DataLoader(Lens(files,boxes,v),batch_size=2 if k=='train' else 1,shuffle=k=='train',collate_fn=collate,num_workers=0) for k,v in groups.items()}
    print('正在加载 COCO 预训练检测模型',flush=True)
    m=build_detector(True).to(DEVICE)
    for p in m.backbone.parameters():p.requires_grad=False
    opt=torch.optim.SGD([p for p in m.parameters() if p.requires_grad],lr=.001,momentum=.9,weight_decay=.0005)
    best=-1.;hist=[]
    for epoch in range(1,args.epochs+1):
        m.train();m.backbone.eval();losses=[]
        for i,(ims,ts,_) in enumerate(loaders['train'],1):
            loss=sum(m([im.to(DEVICE) for im in ims],[{k:v.to(DEVICE) for k,v in t.items()} for t in ts]).values())
            if not torch.isfinite(loss):raise RuntimeError('训练Loss非有限，停止保存')
            opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()));print(f'Epoch {epoch} batch {i}/{len(loaders["train"])} loss {losses[-1]:.4f}',flush=True)
        rows=evaluate(m,loaders['val']);mean=float(np.mean([r['iou'] for r in rows]));r50=float(np.mean([r['iou']>=.5 for r in rows]));r75=float(np.mean([r['iou']>=.75 for r in rows]));hist.append(dict(epoch=epoch,loss=float(np.mean(losses)),mean_iou=mean,iou50=r50,iou75=r75));print(hist[-1],flush=True)
        write_csv(ROI_QC_DIR/'roi_detector_history.csv',hist,list(hist[0]))
        if mean>best:
            best=mean;save_checkpoint(ROI_DETECTOR_MODEL,dict(model_state_dict=m.state_dict(),model_name='fasterrcnn_mobilenet_v3_large_320_fpn',split_hash=split_hash(s),mean_iou=mean,epoch=epoch,num_classes=2));write_csv(ROI_QC_DIR/'roi_detector_val_predictions.csv',rows,list(rows[0]))
    ck=load_checkpoint(ROI_DETECTOR_MODEL)
    if ck.get('split_hash')!=split_hash(s):raise RuntimeError('最终检测权重与划分不匹配')
    print('最佳验证IoU:',best,'模型:',ROI_DETECTOR_MODEL,'大小:',ROI_DETECTOR_MODEL.stat().st_size,'字节')
if __name__=='__main__':main()
