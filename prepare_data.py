from common import *
if __name__=='__main__':
    files=raw_files()
    names=[roi_name(n) for n in files]
    if len(set(names))!=len(names):raise ValueError('ROI输出文件名冲突，请先更正原图命名')
    s=splits(files); boxes=load_boxes(files)
    print('原图:',len(files),'人工标注:',len(boxes))
    for k in ('train','val','test'):
        print(k,'患者:',sum(v==k for v in s.values()),'图片:',sum(s[patient_id(n)]==k for n in files),'标注:',sum(s[patient_id(n)]==k for n in boxes))
    print('固定划分:',SPLIT_FILE)
