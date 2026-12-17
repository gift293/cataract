# -*- coding: utf-8 -*-
"""Build a reviewable label template without modifying official labels or ROI data."""
import csv
from collections import Counter
from config import (CSV_ENCODING, RAW_DIR, ROI_DIR, DATA_DIR, LABELS_FILE,
                    ROI_MANIFEST, IMAGE_EXTENSIONS, CLASS_NAMES)


def read_rows(path, required):
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f'{path.name} 缺少列: {required}')
        return list(reader)


def norm(value):
    return (value or '').strip().replace('\\', '/')


def roi_name(path):
    from pathlib import PurePosixPath
    p = PurePosixPath(path)
    stem = p.stem if p.stem.lower().endswith('_roi') else p.stem + '_roi'
    return str(p.with_name(stem + '.png'))


def main():
    names = sorted(p.relative_to(RAW_DIR).as_posix() for p in RAW_DIR.rglob('*')
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not names:
        raise ValueError(f'原图目录为空: {RAW_DIR}')
    target = DATA_DIR / 'labels_template.csv'
    if target.exists():
        raise SystemExit(f'模板已存在，为防止覆盖已填写内容，请先查看或重命名: {target}')
    old = read_rows(LABELS_FILE, ['filename', 'label'])
    labels = {}
    for i, row in enumerate(old, 2):
        name, label = norm(row.get('filename')), (row.get('label') or '').strip()
        if not label:
            continue
        if not name or label not in CLASS_NAMES or name in labels:
            raise ValueError(f'labels.csv 第{i}行异常: {name!r}, {label!r}。请核对原始专家标签，不自动修改。')
        labels[name] = label
    manifest = {}
    for row in read_rows(ROI_MANIFEST, ['raw_filename', 'roi_filename']):
        n, roi = norm(row['raw_filename']), norm(row['roi_filename'])
        if n in manifest:
            raise ValueError(f'ROI清单重复: {n}')
        manifest[n] = roi
    aliases = {n: {n, roi_name(n), manifest.get(n, '')} - {''} for n in names}
    owners = {}
    for n, keys in aliases.items():
        for key in keys:
            if key in owners and owners[key] != n:
                raise ValueError(f'文件名匹配存在歧义: {key}。请核对原图命名。')
            owners[key] = n
    rows, used = [], set()
    for n in names:
        hits = aliases[n] & labels.keys()
        values = {labels[k] for k in hits}
        if len(values) > 1:
            raise ValueError(f'原图与ROI标签冲突: {n}')
        used.update(hits)
        rows.append({'filename': n, 'label': next(iter(values), '')})
    # Never silently discard old unmatched confirmed labels.
    unmatched = sorted(labels.keys() - used)
    if unmatched:
        print('以下既有标签未匹配当前原图，原 labels.csv 将保留：')
        for key in unmatched:
            print('  ', key, labels[key])
    with target.open('x', encoding=CSV_ENCODING, newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'label'])
        writer.writeheader()
        writer.writerows(rows)
    counts = Counter(r['label'] for r in rows)
    roi_count = sum(bool(manifest.get(n)) and (ROI_DIR / manifest[n]).is_file() for n in names)
    print('原图:', len(names), '| 清单中且存在的ROI:', roi_count)
    print('已匹配标签:', {c: counts[c] for c in CLASS_NAMES}, '| 待专家填写:', counts[''])
    print('模板已生成:', target)
    print('请填写专家确认的标签。未匹配旧标签需先核对。此脚本不修改正式标签、划分、图片或权重。')


if __name__ == '__main__':
    main()
