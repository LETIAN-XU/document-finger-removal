# FairScan v2.1 实拍分割核查

样本源自 pynicolas 的 [FairScan Dataset v2.1](https://github.com/pynicolas/fairscan-dataset/releases/tag/v2.1)，采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。选取的 24 张均为手持文档实拍候选，覆盖书页、票据、地图、名片、乐谱等。官方影像及四角按原路径读取，原作者提供的官方 train/val 路径只用于定位文件。24 张照片均独立于本项目模型拟合和阈值选择。

## 拉正和粗标

1. 读取官方归一化四角，将坐标转换为原图像素后调用项目原有的 `scan.rectify`。在拉正图和原图上逐张辨认落在目标页内的实体手指或指甲。依目标页可见的物理边缘排除纸后手指、相邻页和投影。纸张掩膜未参与粗标及计分。
2. 在运行模型预测前冻结 AI 辅助目视粗标。坐标使用拉正图的 0–1000 相对标尺，可直接重绘。该标注为单次视觉近似，边缘、阴影和极窄指尖的定位存在误差，未做独立双标复核。
3. 清单共 19 张正例和 5 张负例。相同目标页或同一书籍跨页中的明显配对在清单中共享组号，共 18 组。组选取仅依据图像可辨认的内容。清单将 19 张正例的逐图印刷内容遮挡情况记录为 `no` 或 `unclear`。其中 48、167、825 三张标为 `unclear`，无法确认遮住了具体文字或刻度。
4. 对所有方法使用同一张官方四角拉正图。肤色规则调用 `finger.mask(page, None)`。V1 使用 `finger.load()`，V2 使用 `FingerNet` 加载 V2 权重。两个网络通过项目同一个 `finger.mask` 入口进行分割，输入 128×180，二值阈值为 0.5。逐图 IoU 等掩膜指标仅在正例上汇总均值和中位数。负例报告预测非空次数及预测覆盖页图面积比例。全页拉正输出作为计分域。
5. 该候选子集主要是边缘手指出现的真实场景核查。样本少且含同页复拍，不能据此估计分布层面的泛化性能。无对应的干净页真值，实拍数据只用于分割核查，未计算恢复 MAE 或正文恢复准确率。

## 本地复现

先将课程包中的 real_annotations_v2.json 放在仓库根目录。安装依赖后运行下列命令。

```bash
mkdir -p v2data
curl -fL https://github.com/pynicolas/fairscan-dataset/releases/download/v2.1/fairscan-dataset-v2.1.zip -o v2data/fair.zip
python real_v2.py v2data/fair.zip --images-dir v2data/real
```

可用 `FairScan-24张手持文档实拍.zip` 替换全量 ZIP。若仅复核粗标，加 `--prepare-only --all-images`，无需模型权重。若只运行肤色规则与 V1，加 `--baselines-only`。V2 默认加载 `models/finger_v2.pt`，也可通过 `--v2-weights` 指定权重。

结果写入 `results/v2/`。完整评估生成 `real_samples.csv` 和 `real_metrics.json`，基线模式额外带 `real_baselines_` 前缀。机器可读汇总记录了清单和权重的 SHA-256 与运行环境版本。通过 `--images-dir` 保存 167、466、490、736、825 五张演示图的原图、拉正图、参考掩膜、模型掩膜及拼图。这五个样本覆盖刻度区、印刷文字旁、浅色指甲、纸外负例和深色纸边五类情况。拼图注明来源、作者、许可和 AI 辅助粗标。
