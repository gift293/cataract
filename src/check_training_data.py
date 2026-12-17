"""检查正式训练数据；生成审核报告与标签模板，不修改原标签、划分、权重。"""
from collections import Counter, defaultdict
from common import (DATA_DIR, RAW_DIR, ROI_DIR, ROI_MANIFEST, LABELS_FILE,
                    SPLIT_FILE, CLASS_NAMES, ROI_BOXES_FILE, read_csv, write_csv,
                    raw_files, splits, patient_id, split_hash, roi_name)


def name_key(n):
    return (n or '').strip().replace('\\', '/')


def main():
    files = raw_files()
    manifest = read_csv(ROI_MANIFEST)
    labels = read_csv(LABELS_FILE)
    print('原图:', len(files), '人工框:', len(read_csv(ROI_BOXES_FILE)),
          'ROI清单:', len(manifest), '标签行:', len(labels))
    print('ROI目录:', ROI_DIR, '| 标签:', LABELS_FILE)
    if not SPLIT_FILE.is_file():
        raise SystemExit('缺少固定患者划分，请先修复；本脚本不创建或修改划分。')
    s = splits(files)
    h = split_hash(s)
    index = defaultdict(list)
    invalid = []
    for i, r in enumerate(labels, 2):
        n = name_key(r.get('filename'))
        c = (r.get('label') or '').strip()
        if not c:
            continue
        if not n or c not in CLASS_NAMES:
            invalid.append((i, n, c))
        else:
            index[n].append(c)
    print('有效标签文件名数:', len(index), '非法标签行:', len(invalid))
    for row in invalid[:20]:
        print('非法标签:', row)
    counts = {k: Counter({c: 0 for c in CLASS_NAMES}) for k in ('train','val','test')}
    raw_counts = Counter(s[patient_id(n)] for n in files)
    roi_counts = Counter()
    reasons = Counter()
    audit = []
    template = []
    used = set()
    manifest_by_raw = defaultdict(list)
    for r in manifest:
        manifest_by_raw[name_key(r.get('raw_filename'))].append(r)
    for n in sorted(files):
        p = patient_id(n); k = s[p]
        rows = manifest_by_raw.get(n, [])
        r = rows[0] if len(rows) == 1 else {}
        roi = name_key(r.get('roi_filename')) or roi_name(n)
        keys = {n, roi}
        hits = [key for key in sorted(keys) if key in index]
        vals = {c for key in hits for c in index[key]}
        duplicate = any(len(index[key]) > 1 for key in hits)
        label = next(iter(vals)) if len(vals) == 1 and not duplicate else ''
        used.update(hits)
        # 模板沿用精确原图名；不猜测标签、不覆盖现有标签表。
        template.append(dict(filename=n, label=label))
        if len(rows) > 1:
            status = '重复ROI清单记录'
        elif not rows:
            status = '没有审核通过的ROI清单记录'
        elif (r.get('split_hash') != h or r.get('patient_id') != p or r.get('split') != k):
            status = 'ROI清单划分不一致'
        elif not (ROI_DIR / roi).is_file():
            status = 'ROI文件不存在'
        else:
            roi_counts[k] += 1
            if duplicate or len(vals) > 1:
                status = '标签重复或冲突'
            elif not label:
                status = '没有匹配标签'
            else:
                status = 'OK'
                counts[k][label] += 1
        reasons[(k,status)] += 1
        audit.append(dict(split=k, patient_id=p, raw_filename=n, roi_filename=roi,
                          label=label, status=status, matched_label_names=' | '.join(hits)))
    for n in set(manifest_by_raw) - set(files):
        print('ROI清单包含不存在的原图:', n)
    for k in counts:
        print('\n', k, '原图:', raw_counts[k], '有效ROI文件:', roi_counts[k], '实际匹配:', dict(counts[k]))
        for (sp, reason), num in sorted(reasons.items()):
            if sp == k:
                print(' ', reason, ':', num)
    print('\n未匹配任何原图/ROI文件名的标签:', sorted(set(index)-used)[:20])
    print('缺失或异常示例:')
    for row in [x for x in audit if x['status'] != 'OK'][:15]:
        print(row['split'], row['raw_filename'], row['roi_filename'], row['status'])
    report = DATA_DIR / 'training_data_audit.csv'
    target = DATA_DIR / 'labels_aligned_template.csv'
    write_csv(report, audit, ['split','patient_id','raw_filename','roi_filename','label','status','matched_label_names'])
    # 避免覆盖用户已填写的模板。
    if target.exists():
        print('已有模板，未覆盖:', target)
    else:
        write_csv(target, template, ['filename','label'])
        print('标签模板:', target)
    print('逐图报告:', report)
    if all(min(c.values()) > 0 for c in counts.values()) and not invalid:
        print('各集合已匹配四类样本；仍需核对标签冲突、重复和临床质量。')
    else:
        print('当前不满足四分类训练条件。请按报告修复，不要随机填标签或反复划分。')

if __name__ == '__main__':
    main()
