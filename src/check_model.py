"""检查两个模型文件；默认只读。--archive-empty 仅移动零字节文件。"""
import argparse
from datetime import datetime
from config import BEST_MODEL, ROI_DETECTOR_MODEL, MODEL_DIR, CLASS_NAMES, OUTPUT_SIZE
from dl import load_checkpoint, build_classifier, build_detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-empty', action='store_true')
    parser.add_argument('--kind', choices=['all','classifier','detector'], default='all')
    args = parser.parse_args()
    paths = {'classifier': BEST_MODEL, 'detector': ROI_DETECTOR_MODEL}
    ok = True
    for kind, path in paths.items():
        if args.kind != 'all' and args.kind != kind:
            continue
        print('\n检查:', path, flush=True)
        if not path.is_file():
            print('未生成'); ok = False; continue
        size = path.stat().st_size
        print('文件大小:', size, 'bytes')
        if not size:
            print('空文件，不是模型权重'); ok = False
            if args.archive_empty:
                backup = MODEL_DIR / 'empty_backup' / (path.name + '.' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.bak')
                backup.parent.mkdir(parents=True, exist_ok=True)
                path.rename(backup)
                print('已移至:', backup)
            continue
        try:
            ck = load_checkpoint(path)
            if kind == 'classifier':
                if ck.get('class_names') != CLASS_NAMES or ck.get('input_size') != OUTPUT_SIZE:
                    raise ValueError('类别/输入尺寸不匹配')
                model = build_classifier(False, ck['arch'])
            else:
                if ck.get('num_classes') != 2 or ck.get('model_name') != 'fasterrcnn_mobilenet_v3_large_320_fpn':
                    raise ValueError('检测器结构不匹配')
                model = build_detector(False)
            model.load_state_dict(ck['model_state_dict'], strict=True)
            print('权重可读取，模型结构匹配；epoch:', ck.get('epoch'))
            print('注意：结构匹配不代表临床性能已验证。')
            del model, ck
        except Exception as exc:
            ok = False
            print('检查失败:', exc)
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
