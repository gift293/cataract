# 晶状体检测可行性实验

在项目根目录运行。使用 requirements.txt 中的依赖和带 Tk 的 Python。全部影像、标注和权重保存在本机。请一次只启动一个标注或训练进程。原有默认 v3、ROI、质控和分类响应图流程保持独立。

## 1. 先标注

```bat
python main.py --task annotate-lens --annotator reviewer01
```

也可运行 `python tools/annotate_lens.py`。省略标注人时使用系统用户名。首次清单有 47 个文件、36 位患者、46 个不同内容的影像。训练、验证、测试各有 28、10、9 个文件。P015_OD_G5.jpg 和 P015_OD_G7.jpg 内容相同，建议核查来源。训练和评估保留同一哈希的第一条合格记录。旧 CSV 的一个框仅供复核。

* 按文件顺序检查。拖动空白处画框，框内拖动平移，拖四角缩放。可撤销本图编辑，删除后重画。确认后自动保存并前进。上一张和下一张只导航，离开前请确认要保留的编辑。再次启动回到上次位置。
* 唯一类别 lens。用紧贴整体可见外轮廓的矩形，尽量排除虹膜、角膜、眼睑和睫毛。不要沿照明光束、反光、局部混浊或 CAM 热点画框。无需假设形状。矩形只描述外接范围，不能得到像素级轮廓。
* 遮挡或边界难辨选“待复核”，可保留草稿。明确不可见才选“不可见”并确认，这会清空框并作为负样本。验证和测试请在查看任何模型预测前独立标完并冻结。勿根据预测修改评估参考框。
* `data/annotations/lens_detection/v1/annotations_master.json` 是主记录。images 保存全部状态和原图 SHA-256，annotations 仅含确认正框，坐标为原图像素的左上角 x、y、宽、高。不要把没有 annotation 的图一律当负样本。复核表和修改历史同目录保存。训练前备份此目录。
* `data/splits/lens_detection` 保存三个分组清单。沿用 patient_split.csv，读取时统一编号。新患者或无法解析编号会暂停并生成 groups.csv，请按真实患者填写 patient_id 和 split，同一患者双眼必须同组。跨患者重复影像、原图替换或已有分组变化会阻止处理。

## 2. 训练和反馈

```bat
python main.py --task train-lens --model-version v1 --epochs 10
python main.py --task detect-lens --model-version v1
python main.py --task feedback-lens --model-version v1 --annotator reviewer01
python main.py --task train-lens --model-version v2 --epochs 10
python main.py --task evaluate-lens --model-version v2 --split val
python main.py --task compare-lens
```

默认模型版本 v1。训练使用 CPU、Faster R-CNN、ResNet18 FPN。优先读取 models/pretrained 或 Torch Hub checkpoints 下的 resnet18-f37072fd.pth，校验哈希前缀。它提供 ImageNet 骨干，FPN 和检测头从头学习。第 2、4 轮分别解冻 layer4、layer3。仅训练时随机水平翻转。缺权重会停止，无自动下载。

默认先在训练组独立手绘样本上按患者做 3 折验证，需要至少 3 位有独立正框的训练患者，另需验证组至少一个独立正框。可设 `--folds 2`。这是启动条件，样本量仍很小。cv.json 给出各折最佳轮次及 mAP 均值、样本标准差，仅描述折间波动。反馈覆盖独立标注时保留先前手绘参考用于分折。最终模型使用确认过的训练数据，按验证 mAP 选最佳轮次。测试集只在方案冻结后用 `--split test` 单独评估。

每版位于 `models/detector/lens_detector/vN`。dataset.json 固化数据，config.yaml 关联内容哈希和参数，hashes.json 记录权重哈希。best.pth 用于推理，last.pth 用于断点恢复。原命令加 `--resume`，epochs 为总轮数。标注或分组变化后请用新版本重新训练。每折单独存权重，注意磁盘空间。

批量检测生成 `outputs/lens_detection/vN/predictions/all.json`。反馈只展示训练组，红框为原预测，绿色为当前编辑框。直接确认记 ACCEPTED，修改或补画后确认记 CORRECTED。NEEDS_REVIEW 不参与训练。原预测及模型权重哈希保留在确认记录中。保存不会触发即时训练。

## 3. 解读输出

每张图至多一个目标，保留最高分预测。训练结束自动评估验证组。comparisons 中绿色为人工框，红色为预测，黄色包围明显错位框。error_cases 和 statistics 下保留失败图、逐图记录、直方图与汇总。compare-lens 重新推理各版并输出全量同尺度拼图、每页四张总览和同参考集的变化报告至 outputs/lens_detection/comparison。传统基线使用原 v3。反馈框与预测的重合只反映一致性。

IoU50 是所有正图中最高候选 IoU 达到 0.5 的比例。单类 AP 对候选按分数排序，用 101 点插值，mAP50_95 每隔 0.05 取阈值。其余判定使用分数 ≥ 0.5，且 IoU ≥ 0.5 才算命中。定位失败率含错位与漏检，漏检含无框及低分，低分比例分母为全部评估图。中心误差为欧氏距离，尺寸误差为宽高绝对误差均值，均在有有效分数预测的正图上按原图像素计算。无分母时相应误差或精确率为空。小样本结果仅用于可行性分析，分类 CAM 不提供晶状体真值或病灶诊断。
