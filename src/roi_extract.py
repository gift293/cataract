"""Generate candidate ROIs locally. Only human-approved boxes enter formal ROI by default."""
import argparse
from common import *
from vision import classical
from dl import *
from torchvision.transforms.functional import to_tensor

@torch.no_grad()
def predict(m,im):
    p=m([to_tensor(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).to(DEVICE)])[0]
    if not len(p['boxes']):return None,0.
    return p['boxes'][0].cpu().tolist(),float(p['scores'][0])

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['detector','classical'],default='detector');p.add_argument('--count',type=int,default=0);p.add_argument('--accept-auto',action='store_true',help='仅在验证并冻结阈值后才使用');p.add_argument('--threshold',type=float,default=ROI_CONFIDENCE_THRESHOLD);args=p.parse_args()
    if not 0<args.threshold<=1:raise ValueError('threshold必须在(0,1]')
    if args.accept_auto and (args.method!='detector' or args.count):raise ValueError('自动接收仅适用于完整检测器批次')
    files=raw_files();s=splits(files);manual=load_boxes(files);m=None
    if args.method=='detector':
        ck=load_checkpoint(ROI_DETECTOR_MODEL)
        if ck.get('split_hash')!=split_hash(s) or ck.get('model_name')!='fasterrcnn_mobilenet_v3_large_320_fpn':raise ValueError('旧模型或患者划分不匹配，请用新版训练')
        m=build_detector().to(DEVICE);m.load_state_dict(ck['model_state_dict']);m.eval()
        print('验证集平均IoU:',ck['mean_iou'],'（不是独立测试精度）')
    names=sorted(files)
    if len({roi_name(n) for n in names})!=len(names):raise ValueError('ROI文件名冲突')
    if args.count: names=[names[i] for i in np.linspace(0,len(names)-1,min(args.count,len(names)),dtype=int)]
    rows=[];manifest=[]
    for i,n in enumerate(names,1):
        im=read_image(files[n]);h,w=im.shape[:2];box=manual.get(n);source='human' if box is not None else args.method;score=None
        if box is None:
            box,score=predict(m,im) if m is not None else classical(im)
        crop=None;cropbox=None;reason=''
        if box is not None:
            try:box=checked_box(box,w,h);crop,cropbox=crop_square(im,box)
            except ValueError as e:reason=str(e);box=None
        if crop is None:status='NO_VALID_BOX';reason=reason or 'no candidate'
        elif source=='human':status='APPROVED_HUMAN'
        elif args.accept_auto and score>=args.threshold:status='AUTO_ACCEPTED'
        else:status='REVIEW'
        out=roi_name(n);approved=status.startswith('APPROVED') or status=='AUTO_ACCEPTED'
        save_image(ROI_QC_DIR/('demo' if args.count else 'batch')/out,draw_box(draw_box(im,box,(0,255,0) if approved else (0,165,255),status),cropbox,(255,255,0)))
        if crop is not None:
            save_image((REVIEW_DIR/'demo_roi' if args.count else ROI_DIR if approved else REVIEW_DIR/'candidate_roi')/out,crop)
        if not approved:save_image(REVIEW_DIR/('demo_original' if args.count else 'original')/out,im)
        coords=box or ('','','','');row=dict(zip(BOX_FIELDS,[n,*coords,w,h]));row.update(source=source,score='' if score is None else round(score,6),status=status,reason=reason,roi_filename=out);rows.append(row)
        if approved:
            manifest.append(dict(raw_filename=n,roi_filename=out,patient_id=patient_id(n),split=s[patient_id(n)],source=source,x1=cropbox[0],y1=cropbox[1],x2=cropbox[2],y2=cropbox[3],split_hash=split_hash(s)))
        print(f'{i}/{len(names)} {n}: {status}',flush=True)
    write_csv(REVIEW_DIR/('demo_candidates.csv' if args.count else 'candidates.csv'),rows,BOX_FIELDS+['source','score','status','reason','roi_filename'])
    if not args.count:
        write_csv(ROI_MANIFEST,manifest,['raw_filename','roi_filename','patient_id','split','source','x1','y1','x2','y2','split_hash'])
    else: print('小批次实验不修改正式清单。')
    print('通过:',len(manifest),'待审核:',len(rows)-len(manifest),'候选及质控:',REVIEW_DIR,ROI_QC_DIR)
if __name__=='__main__':main()
