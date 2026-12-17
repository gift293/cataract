"""OpenCV local review: propose a box, accept or manually correct; save original-pixel coordinates."""
import argparse, shutil
from common import *
from vision import classical

def manual(im):
    show=display(im); H,W=show.shape[:2]; h,w=im.shape[:2]
    x,y,bh,bv=cv2.selectROI('Manual lens ROI - ENTER / C cancel',show,showCrosshair=True,fromCenter=False)
    cv2.destroyWindow('Manual lens ROI - ENTER / C cancel')
    if not bh or not bv:return None
    return checked_box((x*w/W,y*h/H,(x+bh)*w/W,(y+bv)*h/H),w,h)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--count',type=int,default=20); p.add_argument('--all-splits',action='store_true',help='用于冻结模型后的完整ROI复核'); p.add_argument('--redo',action='store_true'); p.add_argument('--blind',action='store_true',help='不显示任何候选框，独立人工标注'); p.add_argument('--split',choices=['train','val','test','all'],default='all'); args=p.parse_args()
    files=raw_files()
    if not files:
        raise ValueError(f'没有找到原图，请检查 {RAW_DIR}')
    if args.count < 1:
        p.error('--count 必须大于0')
    # 标注是数据准备工作：只有显式指定分组时才必须有合法划分。
    # 保留合法划分的默认 test 排除逻辑，不重建或改写异常划分。
    s=None
    if SPLIT_FILE.exists() or args.split!='all':
        try:
            s=splits(files)
        except (ValueError, KeyError, TypeError, OSError, UnicodeError, csv.Error) as exc:
            if args.split!='all':
                raise SystemExit(f'无法按指定集合标注，请先修复患者划分：{exc}') from exc
            print(f'[提示] 患者划分暂不可用：{exc}',flush=True)
    if s is None:
        print('[标注模式] 暂不依赖患者划分；不修改 patient_split.csv。',flush=True)
        print('仅使用传统视觉候选或人工框，不读取旧模型候选。正式测试集应独立盲标。',flush=True)
    boxes=load_boxes(files)
    proposals={r['filename']:r for r in read_csv(REVIEW_DIR/'candidates.csv')} if s is not None and not args.blind else {}
    if ROI_BOXES_FILE.exists():
        backup=ROI_BOXES_FILE.with_suffix('.csv.bak')
        if not backup.exists():shutil.copy2(ROI_BOXES_FILE,backup)
    if s is None:
        pool=[n for n in files if args.redo or n not in boxes]
    else:
        pool=[n for n in files if (args.redo or n not in boxes) and (args.all_splits or s[patient_id(n)]!='test') and (args.split=='all' or s[patient_id(n)]==args.split)]
    print(f'原图 {len(files)} 张，已有标注 {len(boxes)} 张，本轮最多 {min(args.count,len(pool))} 张。',flush=True)
    if not pool:
        print('没有待标注图片。如需复核已有标注，请使用 --redo。')
        return
    rng=random.Random(SEED); rng.shuffle(pool); done=0
    for n in pool:
        if done>=args.count:break
        im=read_image(files[n]); h,w=im.shape[:2]; box=None if args.blind else boxes.get(n)
        if box is None and not args.blind:
            r=proposals.get(n,{})
            try:box=checked_box([float(r[k]) for k in BOX_FIELDS[1:5]],w,h) if (int(r['image_width']),int(r['image_height']))==(w,h) else None
            except (ValueError,KeyError,TypeError):box=None
        if box is None and not args.blind:box,_=classical(im)
        if args.blind:box=manual(im)
        if args.blind and box is None:continue
        while True:
            title='Lens review: ENTER accept | R draw | S skip | Q quit'
            canvas=display(draw_box(im,box,label='Candidate - check full visible lens'))
            cv2.imshow(title, canvas)

            key = cv2.waitKey(0) & 255

            try:
                cv2.destroyWindow(title)
            except cv2.error:
                pass

            if key == 255:
                break
            if key in (ord('q'),27):return
            if key==ord('s'):break
            if key==ord('r') or (key in (13,32) and box is None):
                new=manual(im)
                if new is not None:box=new
                continue
            if key in (13,32) and box is not None:
                try:crop,cropbox=crop_square(im,box)
                except ValueError as e:print(e);continue
                boxes[n]=box
                rows=[]
                for k,b in sorted(boxes.items()):
                    hh,ww=read_image(files[k]).shape[:2]; rows.append(dict(zip(BOX_FIELDS,[k,*b,ww,hh])))
                write_csv(ROI_BOXES_FILE,rows,BOX_FIELDS)
                save_image(ROI_QC_DIR/'manual'/roi_name(n),draw_box(draw_box(im,box),cropbox,(255,255,0)))
                done+=1;print(f'已保存 {done}: {n}',flush=True);break
    cv2.destroyAllWindows()
if __name__=='__main__':main()
