"""Shared data contracts and geometry. Coordinates: original pixel xyxy, exclusive right/bottom."""
import csv, math, random, re, hashlib, json
from pathlib import Path
import numpy as np
import cv2
from config import *
BOX_FIELDS = ['filename','x1','y1','x2','y2','image_width','image_height']

def read_csv(path):
    if not path.exists() or not path.stat().st_size: return []
    with path.open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))

def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('w', encoding=CSV_ENCODING, newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def raw_files():
    return {p.relative_to(RAW_DIR).as_posix():p for p in sorted(RAW_DIR.rglob('*')) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}

def normalize_patient_id(value):
    """把 P6 / P006 等写法统一为 P006 三位补零格式。"""
    m=re.fullmatch(r'P(\d+)',str(value).strip(),re.I)
    if not m: raise ValueError(f'非法患者编号: {value!r}')
    return PATIENT_ID_PREFIX + m.group(1).lstrip('0').zfill(PATIENT_ID_WIDTH)


def patient_id(name):
    m=re.match(r'^(P\d+)(?:_|\.|$)',Path(name).name.upper())
    if not m: raise ValueError(f'无法识别患者编号: {name}；请使用真实患者编号命名，禁止按单图划分。')
    return normalize_patient_id(m.group(1))

def splits(files):
    ids=sorted({patient_id(n) for n in files})
    if len(ids)<5: raise ValueError('至少需要5位不同患者才能建立初步6:2:2划分。')
    if SPLIT_FILE.exists():
        rows=read_csv(SPLIT_FILE); out={r['patient_id']:r['split'] for r in rows}
        if len(out)!=len(rows) or set(out)!=set(ids) or set(out.values())!={'train','val','test'}:
            raise ValueError('患者清单改变或划分异常；请备份旧实验后建立新的划分，不要混用旧权重。')
        return out
    random.Random(SEED).shuffle(ids)
    a=max(1,int(.6*len(ids))); b=max(1,int(.2*len(ids)))
    out={p:('train' if i<a else 'val' if i<a+b else 'test') for i,p in enumerate(ids)}
    write_csv(SPLIT_FILE,[dict(patient_id=p,split=s) for p,s in sorted(out.items())],['patient_id','split'])
    return out

def split_hash(s): return hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()

def read_image(path):
    im=cv2.imdecode(np.fromfile(str(path),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None: raise ValueError(f'无法读取 {path}')
    return im

def save_image(path, im):
    path.parent.mkdir(parents=True,exist_ok=True)
    ok,buf=cv2.imencode('.png',im)
    if not ok: raise IOError(str(path))
    tmp=path.with_name(path.name+'.tmp'); buf.tofile(str(tmp)); tmp.replace(path)

def roi_name(n):
    p=Path(n); stem=p.stem if p.stem.lower().endswith('_roi') else p.stem+'_roi'
    return (p.parent/(stem+'.png')).as_posix()

def checked_box(box,w,h):
    a=np.asarray(box,dtype=float)
    if a.shape!=(4,) or not np.isfinite(a).all() or not (0<=a[0]<a[2]<=w and 0<=a[1]<a[3]<=h): raise ValueError(f'无效框 {box}, image={w}x{h}')
    return (math.floor(a[0]),math.floor(a[1]),math.ceil(a[2]),math.ceil(a[3]))

def load_boxes(files):
    out={}
    for r in read_csv(ROI_BOXES_FILE):
        n=r['filename'].strip().replace('\\','/')
        if n in out or n not in files: raise ValueError(f'标注重复或找不到原图: {n}')
        h,w=read_image(files[n]).shape[:2]
        if (int(float(r['image_width'])),int(float(r['image_height'])))!=(w,h): raise ValueError(f'原图尺寸和标注不一致: {n}')
        out[n]=checked_box([float(r[k]) for k in BOX_FIELDS[1:5]],w,h)
    return out

def crop_square(im,box):
    h,w=im.shape[:2]; x1,y1,x2,y2=checked_box(box,w,h)
    side=min(math.ceil(max(x2-x1,y2-y1)*ROI_MARGIN),w,h)
    if side<max(x2-x1,y2-y1): raise ValueError('图像长宽比不允许完整正方形裁剪')
    x=max(0,min(w-side,round((x1+x2-side)/2))); y=max(0,min(h-side,round((y1+y2-side)/2)))
    if not (x<=x1<x2<=x+side and y<=y1<y2<=y+side): raise ValueError('裁剪将截断目标')
    return cv2.resize(im[y:y+side,x:x+side],(OUTPUT_SIZE,OUTPUT_SIZE),interpolation=cv2.INTER_AREA if side>OUTPUT_SIZE else cv2.INTER_LINEAR),(x,y,x+side,y+side)

def draw_box(im,box,color=(0,255,0),label=''):
    a=im.copy()
    if box is not None:
        x1,y1,x2,y2=map(int,box); cv2.rectangle(a,(x1,y1),(x2-1,y2-1),color,max(1,round(min(a.shape[:2])/180)))
    if label: cv2.putText(a,label,(5,max(20,round(a.shape[0]*.055))),cv2.FONT_HERSHEY_SIMPLEX,max(.4,min(a.shape[:2])/600),color,1,cv2.LINE_AA)
    return a

def iou(a,b):
    if a is None or b is None:return 0.
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union else 0.

def display(im,limit=1000):
    h,w=im.shape[:2]; s=min(1.,limit/max(h,w)); return cv2.resize(im,(max(1,round(w*s)),max(1,round(h*s)))) if s<1 else im.copy()
