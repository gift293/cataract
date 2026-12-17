"""Diagnose and safely repair patient_split.csv for cataract_ai_upgrade."""
import argparse
import csv
import re
import shutil
from datetime import datetime
from common import normalize_patient_id, raw_files, patient_id, splits, write_csv
from config import SPLIT_FILE, MODEL_DIR


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--reset', action='store_true', help='仅在尚未训练模型时重建患者划分')
    args = p.parse_args()
    ids = {patient_id(n) for n in raw_files()}
    print('当前原图患者数量:', len(ids))
    if len(ids) < 5:
        raise SystemExit('至少需要5位患者，请检查 data/raw。')
    if not SPLIT_FILE.exists():
        s = splits(raw_files())
        print('已建立新划分:', SPLIT_FILE)
        return
    normalized = {}
    valid = True
    changed = False
    try:
        with SPLIT_FILE.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if not {'patient_id', 'split'}.issubset(reader.fieldnames or []):
                raise ValueError('CSV 缺少 patient_id 或 split 列')
            for r in reader:
                old = r['patient_id'] or ''
                m = re.fullmatch(r'P(\d+)', old.strip(), re.I)
                if not m:
                    raise ValueError('非法患者编号: ' + old)
                pid = normalize_patient_id(old)
                group = (r['split'] or '').strip().lower()
                if pid in normalized or group not in {'train', 'val', 'test'}:
                    raise ValueError('重复患者或非法划分: ' + old)
                normalized[pid] = group
                changed |= (old != pid or r['split'] != group)
    except (ValueError, TypeError, KeyError, UnicodeError, csv.Error) as e:
        print('旧划分异常:', e)
        valid = False
    same = valid and set(normalized) == ids and set(normalized.values()) == {'train','val','test'}
    if same and not changed:
        print('现有划分正常，不需要修复。')
        return
    if valid:
        print('旧划分患者数量:', len(normalized))
        print('新增患者:', ', '.join(sorted(ids - set(normalized))) or '无')
        print('缺失患者:', ', '.join(sorted(set(normalized) - ids)) or '无')
    weights = [x for x in MODEL_DIR.rglob('*') if x.is_file() and x.stat().st_size > 0 and x.suffix.lower() in {'.pth','.pt','.ckpt','.safetensors'}]
    empty = [x for x in MODEL_DIR.rglob('*.pth') if x.is_file() and x.stat().st_size == 0]
    for x in empty: print('空占位文件（不是有效模型）:', x)
    if weights:
        print('发现已有模型权重，停止修改划分。')
        for x in weights: print(x)
        raise SystemExit('请先完整备份旧实验并在新实验中重新训练，不要混用旧权重。')
    if not same and not args.reset:
        raise SystemExit('患者清单或划分确实不同。确认这是尚未训练的新实验后，使用 --reset 重建。')
    backup = SPLIT_FILE.with_name('patient_split.' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.bak.csv')
    shutil.copy2(SPLIT_FILE, backup)
    print('旧划分已备份:', backup)
    if same:
        write_csv(SPLIT_FILE, [dict(patient_id=k, split=v) for k,v in sorted(normalized.items())], ['patient_id','split'])
        print('已统一患者编号，原 train/val/test 归属保持不变。')
    else:
        SPLIT_FILE.unlink()
        try:
            splits(raw_files())
        except Exception:
            shutil.copy2(backup, SPLIT_FILE)
            raise
        print('已建立新的患者级划分。旧实验的 ROI 清单、验证结果不得作为新实验结果，请重新生成。')
    s = splits(raw_files())
    for group in ('train','val','test'):
        print(group, sum(v == group for v in s.values()), '位患者')
    print('修复完成。请重新运行 prepare_data.py。')


if __name__ == '__main__':
    main()
