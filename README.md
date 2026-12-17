# cataract_ai 工程化重构说明

晶状体框选请先看[人工标注、训练与反馈指南](LENS.md)，从 `python main.py --task annotate-lens` 开始。

本项目用于《基于深度学习与 Grad-CAM 的年龄相关性白内障影像智能分级研究》。
本次重构把原先按版本复制主程序的开发方式，改为**统一入口 + 配置化版本注册 + 模块化算法 + 三级输出目录 + 全局索引**。

## 1. 运行入口

解释器：`G:\anaconda\envs\pytorch_env\python.exe`

```bat
python main.py
python main.py --version v4
python main.py --version all --limit 5
python main.py --cam-mode classical
python main.py --task organize --apply --archive-source
python main.py --task compare
python main.py --task statistics --charts
python main.py --task all --limit 2
python main.py --versions
```

- 默认 `--task process --version stable --cam-mode auto`，稳定版本为 v3。
- `--task organize` 默认 dry-run；只有 `--apply` 才写文件。
- `--archive-source` 在 SHA-256 校验通过后把历史目录**移动**到 `archive/legacy_outputs`，不删除。
- `--rollback` 依据迁移账本撤销迁移。
- 全流程无 GUI 窗口、无浏览器、不联网下载权重、不读取专家标签、不修改 `data/raw`。

## 2. 目录结构

```text
main.py                  唯一主入口
configs/default.yaml, v1..v4.yaml
data/raw                 原始裂隙灯影像（唯一保存的原始影像）
data/labels,annotations,splits   标准化数据表副本（原 CSV 仍在 data/ 根目录）
src/core                 配置、版本注册表、处理流水线
src/preprocessing        影像读取、增强、光照统计
src/localization         Hough/椭圆/小瞳孔/宽兜底/融合扩展点
src/roi                  ROI 裁剪与质量统计
src/networks             ResNet18/EfficientNet/Faster R-CNN
src/explainability       Grad-CAM/Grad-CAM++/热点/可视化
src/quality_control      清晰度、反光、响应质量
src/statistics           统计表、摘要与图表
src/experiment           输出布局与 master_index
src/comparisons          跨版本对比图
tools                    历史迁移、对比图、统计命令行工具
outputs/images|comparisons|numerical|statistics|manifests|reports|runs
archive/legacy_scripts   21 个历史脚本原始版本
archive/legacy_outputs   已迁移的历史输出目录
```

输出统一按 **内容类型 — 版本 — 批次** 组织，例如：

```text
outputs/images/roi/v3/20261210_214849_698472/
outputs/images/heatmap/gradcam/v2/20261210_203201_435968/
outputs/numerical/cam_values/v3/20261210_214849_698472/
```

## 3. 新旧脚本功能对应

| 历史脚本 | 新模块 / 处理 |
|---|---|
| main.py | src/localization/v1.py + src/core/pipeline.py |
| main_local.py | 与 main.py 重复，归档 |
| main_v2.py | src/localization/v2.py + src/roi/quality.py + 质控总览 |
| main_v3.py | src/localization/pupil.py（稳定算法） |
| main_v4.py | 项目内未发现，标为不可用，禁止伪造 |
| vision.py | src/localization/{hough,ellipse}.py |
| dl.py | src/networks/{efficientnet,faster_rcnn}.py |
| gradcam.py / gradcam_demo.py | src/explainability/{gradcam,gradcam_plus_plus,hotspot}.py |
| roi_extract.py / auto_roi.py | src/roi/extractor.py + 归档 |
| train.py / train_roi_detector.py / evaluate_roi.py | src/training、src/evaluation（保留正式训练接入点） |
| check_model.py / check_training_data.py / repair_patient_split.py | 归档，数据表副本已标准化 |
| config.py / common.py | src/core/config.py + src/utils/* |

## 4. 文件命名与索引

统一命名：`原图编号__版本__内容类型__算法__输入类型__网络层__批次.扩展名`；批次在父目录时可省略。
无法确定来源的结果标记为 `unknown`，不根据 G1/G2/G3 推断严重程度。

全局索引：`outputs/manifests/master_index.csv`，字段包括 image_id、raw_filename、source_sha256、
version、run_id、output_type、algorithm、model_name、model_weight_hash、feature_layer、
output_path、output_sha256、candidate_box、candidate_score、roi_width/height、sharpness、
brightness、contrast、reflection_ratio、hotspot_area_ratio、response_reflection_overlap、qc_status、created_at。

**没有专家标签与人工参考标注时不计算 Accuracy/Precision/Recall/F1/Dice/Kappa。**
算法间候选框 IoU 仅作为一致性指标，见 `outputs/statistics/tables/algorithm_consistency_iou.csv`。

## 5. 历史迁移与校验

`tools/organize_outputs.py` 扫描 demo/demo_v2/demo_v3/demo_v4/gradcam/gradcam_demo/roi_qc/training，
识别版本、批次、内容类型与原图编号，用 SHA-256 校验并写迁移账本
`outputs/manifests/migration_ledger.json`。报告在 `outputs/reports/organize/`。

本次迁移结果：历史 1648 个文件全部保留（复制+校验），无冲突；其中 7 个 run 缺少版本元数据，
按规范标记 `unknown`，未擅自推断为 V1/V4。旧目录已移动到 `archive/legacy_outputs`。

## 6. PyCharm 运行

设置解释器为 `G:\anaconda\envs\pytorch_env\python.exe`，Run Configuration 指向项目根目录 `main.py`，
Working directory 设为项目根目录。参数示例：`--version v3 --limit 5 --cam-mode classical`。

## 7. 尚未解决 / 后续规范

- V4 源码缺失：找到后放入 `archive/legacy_scripts/`，补充 `configs/v4.yaml` 的 source/params 并在注册表中注册后才可启用。
- 正式四分类模型与 Faster R-CNN 模型权重目前为空占位文件，训练与专家标签接入为后续工作。
- `unknown` 版本历史结果的来源需人工核对原始实验记录后才能重新标注。
- 新增算法必须放入对应 `src/` 子模块，通过 `configs/vN.yaml` + 注册表启用，禁止复制整份 main.py。
