"""Patient-separated four-class classification. Expert labels are mandatory."""
import argparse
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from sklearn.metrics import accuracy_score,f1_score,cohen_kappa_score,confusion_matrix,classification_report
from common import *
from dl import *

class Grading(Dataset):
    def __init__(self,rows,training=False):self.rows=rows;self.tf=transform(training)
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(ROI_DIR/r['roi_filename']) as im:x=self.tf(im.convert('RGB'))
        return x,CLASS_NAMES.index(r['label']),r['roi_filename']

def records():
    s=splits(raw_files());manifest=read_csv(ROI_MANIFEST);labels={}
    if not manifest:raise ValueError('没有审核通过的ROI，请先运行roi_extract.py并审核')
    for r in read_csv(LABELS_FILE):
        n=r['filename'].strip().replace('\\','/');label=r['label'].strip()
        if not label:continue
        if label not in CLASS_NAMES:raise ValueError(f'非法分级 {n}: {label}；需要专家确认四分类')
        if n in labels:raise ValueError(f'标签重复 {n}')
        labels[n]=label
    result={k:[] for k in ('train','val','test')};used=set();seen=set()
    for r in manifest:
        n=r['raw_filename'];roi=r['roi_filename']
        if n in seen:raise ValueError(f'ROI清单重复 {n}')
        seen.add(n)
        if r['split_hash']!=split_hash(s) or r['patient_id']!=patient_id(n) or r['split']!=s[patient_id(n)]:raise ValueError('ROI清单划分不一致')
        matches={labels[k] for k in {n,roi} if k in labels}
        if len(matches)>1:raise ValueError(f'原图与ROI标签冲突 {n}')
        if not matches:continue
        used.update(k for k in {n,roi} if k in labels)
        if not (ROI_DIR/roi).is_file():raise FileNotFoundError(ROI_DIR/roi)
        result[r['split']].append(dict(r,label=matches.pop()))
    if set(labels)-used:print('未匹配已审核ROI的标签数量:',len(set(labels)-used))
    for k,v in result.items():
        counts={c:sum(r['label']==c for r in v) for c in CLASS_NAMES};print(k,counts)
        if not v or min(counts.values())==0:raise ValueError(f'{k}缺少类别；请补充专家标注，不要反复重划分测试集。')
    return s,result

def run(m,loader,criterion,opt=None):
    m.train(opt is not None);ys=[];ps=[];rows=[];losses=[]
    with torch.set_grad_enabled(opt is not None):
        for batch_idx,(x,y,n) in enumerate(loader,1):
            x,y=x.to(DEVICE),y.to(DEVICE);logits=m(x);loss=criterion(logits,y)
            if not torch.isfinite(loss):raise RuntimeError('非有限Loss')
            if opt is not None:
                opt.zero_grad();loss.backward();opt.step()
                print(f'  Batch {batch_idx}/{len(loader)} | Loss {loss.item():.4f}',flush=True)
            probs=logits.detach().softmax(1);conf,p=probs.max(1);ys+=y.cpu().tolist();ps+=p.cpu().tolist();losses.append(float(loss.detach()))
            rows.extend(dict(filename=a,true_label=CLASS_NAMES[b],pred_label=CLASS_NAMES[c],confidence=d) for a,b,c,d in zip(n,y.cpu().tolist(),p.cpu().tolist(),conf.cpu().tolist()))
    return dict(loss=float(np.mean(losses)),accuracy=accuracy_score(ys,ps),macro_f1=f1_score(ys,ps,labels=list(range(4)),average='macro',zero_division=0),kappa=cohen_kappa_score(ys,ps,labels=list(range(4)),weights='quadratic')),rows,ys,ps

def data_hash(r):
    h=hashlib.sha256()
    for split in sorted(r):
        for row in sorted(r[split],key=lambda x:x["roi_filename"]):
            h.update(json.dumps(row,sort_keys=True).encode());h.update((ROI_DIR/row["roi_filename"]).read_bytes())
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=30);p.add_argument('--batch-size',type=int,default=4);p.add_argument('--arch',default='efficientnet_b3',choices=['efficientnet_b3','efficientnet_b0','efficientnet_b4','resnet50']);p.add_argument('--test',action='store_true',help='仅在最终模型冻结后评估测试集');a=p.parse_args()
    if a.epochs < 1 or a.batch_size < 1: p.error('epochs 和 batch-size 必须大于0')
    print('白内障分类训练 | 设备:', DEVICE, flush=True)
    seed();s,r=records();fingerprint=data_hash(r)
    path=BEST_MODEL if a.arch=='efficientnet_b3' else MODEL_DIR/(a.arch+'.pth');out=OUTPUTS_DIR/'training'/a.arch
    loaders={k:DataLoader(Grading(v,k=='train'),batch_size=a.batch_size,shuffle=k=='train',num_workers=0) for k,v in r.items()}
    counts=np.array([sum(x['label']==c for x in r['train']) for c in CLASS_NAMES]);criterion=nn.CrossEntropyLoss(weight=torch.tensor(counts.sum()/(4*counts),dtype=torch.float32,device=DEVICE))
    if a.test:
        ck=load_checkpoint(path)
        if ck['split_hash']!=split_hash(s) or ck['class_names']!=CLASS_NAMES or ck['arch']!=a.arch or ck.get('data_hash')!=fingerprint:raise ValueError('模型与数据不匹配')
        m=build_classifier(False,a.arch).to(DEVICE);m.load_state_dict(ck['model_state_dict']);met,rows,ys,ps=run(m,loaders['test'],criterion)
        print(met);print(classification_report(ys,ps,labels=list(range(4)),target_names=CLASS_NAMES,zero_division=0));print(confusion_matrix(ys,ps,labels=list(range(4))))
        write_csv(out/'test_predictions.csv',rows,list(rows[0]));write_csv(out/'test_metrics.csv',[met],list(met));write_csv(out/'confusion_matrix.csv',[dict(true_label=CLASS_NAMES[i],**{c:int(v) for c,v in zip(CLASS_NAMES,row)}) for i,row in enumerate(confusion_matrix(ys,ps,labels=list(range(4))))],['true_label',*CLASS_NAMES]);return
    print('正在加载预训练模型:',a.arch,flush=True)
    m=build_classifier(True,a.arch).to(DEVICE);opt=torch.optim.Adam(m.parameters(),lr=1e-4,weight_decay=1e-4);best=-1.;hist=[];patience=0
    for e in range(1,a.epochs+1):
        print(f'Epoch {e}/{a.epochs}',flush=True)
        tr,*_=run(m,loaders['train'],criterion,opt);va,*_=run(m,loaders['val'],criterion);row=dict(epoch=e,**{'train_'+k:v for k,v in tr.items()},**{'val_'+k:v for k,v in va.items()});hist.append(row);print(row,flush=True);write_csv(out/'history.csv',hist,list(row))
        if va['macro_f1']>best:
            best=va['macro_f1'];patience=0;save_checkpoint(path,dict(model_state_dict=m.state_dict(),class_names=CLASS_NAMES,input_size=OUTPUT_SIZE,arch=a.arch,split_hash=split_hash(s),data_hash=fingerprint,epoch=e,val_macro_f1=best))
        else:patience+=1
        if patience>=7:break
    ck=load_checkpoint(path)
    if ck.get('data_hash')!=fingerprint or ck.get('arch')!=a.arch:raise RuntimeError('最终权重与本次数据不匹配')
    print('最佳模型:',path,'大小:',path.stat().st_size,'字节；测试集未用于选模；最终冻结后使用 --test',flush=True)
if __name__=='__main__':main()
