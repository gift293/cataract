# CHANGELOG

## 2026-12-10 工程化重构

- 建立唯一入口 `main.py`，支持 process / organize / compare / statistics / all 任务。
- 建立 `configs/default.yaml` 与 v1–v4 版本配置；V4 因源码缺失标记为不可用。
- 拆分 `src/` 为 core / preprocessing / localization / roi / networks / explainability /
  quality_control / statistics / experiment / comparisons / utils 等模块。
- 归档 21 个历史脚本到 `archive/legacy_scripts/`，历史输出到 `archive/legacy_outputs/`。
- 建立三级输出目录（内容类型—版本—批次）与统一图片命名规则。
- 建立 `outputs/manifests/master_index.csv` 全局索引与 SHA-256 迁移账本。
- 生成 141 张跨版本 ROI/定位/热力图对比图，缺失版本显示 Missing。
- 数据表标准化副本写入 data/labels、data/annotations、data/splits，原文件保留。
- 运行验证：v3 小样本与 v1/v2/v3 全版本流程均成功；历史迁移 1648 个文件、0 冲突；最终索引 1687 行、141 张跨版本对比图。

## 版本说明

- v1：Hough + 椭圆 + 中心先验候选定位。
- v2：沿用 v1 定位，增加启发式质控与批量总览。
- v3（当前稳定版）：灰度/Lab 双通道小瞳孔候选 + 反光惩罚 + 宽范围兜底。
- v4：源码未发现，禁止将 v3 结果改写为 v4。
