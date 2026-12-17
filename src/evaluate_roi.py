"""Compare classical and detector on same human reference boxes; test only after freezing."""
import argparse
from common import *
from dl import *
from vision import classical
from roi_extract import predict

def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--threshold',type=float,default=ROI_CONFIDENCE_THRESHOLD);a=p.parse_args()
    if not 0<a.threshold<=1:raise ValueError('阈值范围错误')
    files=raw_files();s=splits(files);boxes=load_boxes(files);ck=load_checkpoint(ROI_DETECTOR_MODEL)
    if ck.get('split_hash')!=split_hash(s):raise ValueError('模型划分不匹配')
    m=build_detector().to(DEVICE);m.load_state_dict(ck['model_state_dict']);m.eval();rows=[]
    for n,b in boxes.items():
        if s[patient_id(n)]!=a.split:continue
        im=read_image(files[n]);c,cs=classical(im);d,ds=predict(m,im)
        rows.append(dict(filename=n,patient_id=patient_id(n),classical_iou=iou(c,b),detector_iou=iou(d,b),detector_score=ds,accepted=int(d is not None and ds>=a.threshold)))
    if not rows:raise ValueError('此集合没有人工参考框')
    print('样本/患者:',len(rows),len({r['patient_id'] for r in rows}))
    for key in ('classical_iou','detector_iou'):
        v=np.array([r[key] for r in rows]);print(key,'mean=',v.mean(),'IoU50=',np.mean(v>=.5),'IoU75=',np.mean(v>=.75))
    accepted=[r for r in rows if r['accepted']];print('自动候选接受率:',len(accepted)/len(rows),'接受框中IoU>=.75比例:',sum(r['detector_iou']>=.75 for r in accepted)/len(accepted) if accepted else 'N/A')
    write_csv(ROI_QC_DIR/('evaluation_'+a.split+'.csv'),rows,list(rows[0]))
if __name__=='__main__':main()
