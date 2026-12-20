# 文档去手指遮挡与同页文字恢复

第四版在本地预测手指掩膜。单张照片只能推测留白，正文优先从同一原件的另一张照片取回。没有可靠观测时保留待复核区域。重要字段请对照原件，一张完全遮住改动的主图无法证明参考版本正确。

本仓库发布代码、模型、合成示例及说明。逐样本记录、数据清单和 FairScan 手指粗标随课程包单独提供。将第四版实验附录单独解压，进入其中的 finger-study 目录可查看记录和复现实拍核查。合成实验清单可用 prepare_v2.py 重建，无需附录。

## 本机运行

建议 Python 3.11 或更新版本，安装依赖后可离线演示。

```bash
git clone https://github.com/LETIAN-XU/document-finger-removal.git
cd document-finger-removal
python -m pip install -r requirements.txt
python demo_v4.py
```

打开 http://127.0.0.1:8765 。按 Ctrl+C 停止。程序只绑定本机。请勿将它作为公网文件服务。

## 第四版实验与演示

默认选项按参考图切换模型。单帧用部分解冻的 MobileNetV3-Small 定位手指，双帧沿用 V3 页边筛选和几何配准。点选辅助只适合确认过的空白。预览不作为原文证据。可选运行 `python repair_v4.py` 下载并校验 [Big-LaMa JIT](https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt)，再重启服务。未下载时保留 Telea 和 NS。建议使用 Python 3.11 或 3.12。

1. 要重现录像起始画面，先手选 V2，运行 623，比较单帧预览，再开启同页参考、下载成品。切换错版与重叠示例。
2. 选回 V4，分别上传 [85000 主图](examples/85000_first.png) 和 [参考](examples/85000_second.png)，检查 1867、7826。两张都是合成测试输入。
3. 课程附录内的 `finger-study` 已含完整仓库。它和 `实拍扩充` 保持同级时可随机抽测 30 帧。公开版不含数据，自动隐藏抽测入口。

|方案|MIDV 正例 25 帧平均 IoU|FairScan 正例 19 张平均 IoU|合成单编号双帧读全|
|---|---:|---:|---:|
|V3|34.35%|20.82%|85/120|
|部分解冻|73.75%|28.01%|0/120|
|合成回放|70.68%|36.21%|47/120|

实拍只评估分割。MIDV 按样张 01–35 训练、36–50 留出。留出结果已用于比较方案。标签来自 AI 辅助粗标，未双人核验。合成编号固定裁切并用 Tesseract 评分。没有真实同页干净稿，不能从表中推断真实文字恢复率。

在附录的 finger-study 中运行 `python robust_v4.py` 复核边界敏感性。另存副本后运行 `python ablate_v4.py` 可重训五组网络，会覆盖结果。准备下文合成素材后用 `python replay_v4.py` 重训回放版，`python partial_pairs.py partial` 或 `python partial_pairs.py replay` 复核编号。安装 LaMa 和 Tesseract 英文模型后可运行 `python evaluate_v4.py`。测试命令为 `python -m pytest -q`，需另装 pytest。

MIDV-500 由 V. V. Arlazarov、K. Bulatov、T. Chernov、V. L. Arlazarov 发布，[论文与来源](https://doi.org/10.18287/2412-6179-2019-43-5-818-824)。使用手持视频抽帧、透视拉正并粗标，相关改编和新增的两份 V4 权重按 [CC BY-SA 2.5](https://creativecommons.org/licenses/by-sa/2.5/) 提供。其他上游素材各自遵循原许可。

## 旧版复核

运行 `python demo.py` 可对照原来的 V2 和 V3 界面。以下录像描述对应旧版。

1. 内置合成页 623 先单帧运行。看分割、填补预览和未恢复区域。勾选同页参考，再次运行，第二行开头应能看到 Sample。绿色为参考取样位置。下载按钮保存右侧成品。
2. 保持 623 主图，导入 [改过一个可见词的参考](examples/wrong_visible.png) 再运行，查看参考补回像素是否为零。选择 626 可查看两帧遮挡重叠时的残留。
3. 分别导入 [四位数主图](examples/number.png) 和 [同页参考](examples/number_ref.png)。与录像中 55001 相同。示例是程序合成输入，推理不读取干净原稿或标签。
4. 对自己的照片可启用“先拉正纸页”。单帧运行后，确定手指仅覆盖空白时，点“点选空白页边”并点击左图的指尖。该独立辅助操作使用肤色连通域加边界膨胀和 Telea 填补，只处理点选位置，可能擦掉字。重新运行退出辅助模式。自动评测不使用点选。
5. 录像的两张真实照片为 FairScan 466、167，使用官方四角拉正。按下方命令导出后，在浏览器导入 `v2data/real/466_rectified.png` 等文件，不再勾选拉正。466 的指尖在左边中部偏上。图像来源及改编见[实拍说明](results/v2/real_protocol.md)。

## 第三版实验

右上角可切换为 **V3 · MobileNetV3 页边筛选**。默认保留 V2，方便对照原演示。发布的 V3 采用 256×352 输入，冻结 torchvision MobileNetV3-Small 的 ImageNet 特征，拼接多尺度特征和颜色，由卷积分割头输出概率，再筛选贴边且面积合理的连通区域。该先验可能漏掉不接触页边的手。

|合成任务，各 120 组|直接第二张|按 V2 掩膜面积择优|V2 融合|V3 融合|干净图|
|---|---:|---:|---:|---:|---:|
|一个编号完整读对|91|66|68|85|89|
|两个编号同时读对|1|1|47|59|62|

每个编号四位数字，使用预先指定窗口。第一组的目标始终在第二张露出，第二组的两张照片各遮挡不同编号。第二组的 V3 字符错误率为 9.27%。合成数字实验无法说明真实中文全文识别率。

在已查看的 FairScan 19 张正例上，高分辨率版筛选前后平均 IoU 为 11.85% 和 20.82%，筛选后召回率 77.71%。小图版 IoU 为 22.26%，肤色规则为 21.30%。另筛选 41 张无明显手指页，V2 和 V3 的平均误报面积为 4.40% 和 0.23%，出现任何误报的页面分别为 34 和 17 张。粗标、重复场景和数量均限制外推。

复用下方 V2 数据准备流程。演示无需训练或附录。复测 FairScan 时使用附录内的 finger-study 目录。训练从 torchvision 获取预训练权重，会覆盖同名模型。可跳过训练，直接用仓库中的两个 V3 权重。运行前准备 OSR、指尖素材和对应清单。

```bash
python train_edge.py                 # 可选，两档尺寸各 10 轮
python eval_edge.py v2data/fair.zip
python negatives_v3.py v2data/fair.zip
python adapt_v3.py v2data/fair.zip   # 六折探索，仅微调分割头
python pairs_v3.py                   # 需要 Tesseract eng
python pairs_v3.py --edge
```

结果写入 results/v3。微调按 18 个书页组整组留出，每折 3 组，三个种子的正例 IoU 约 30%。这些折内模型并未部署，结果不能当成全新独立测试。源码见 [分割模型](edge_v3.py)、[训练](train_edge.py) 和 [双帧对照](pairs_v3.py)。

## 第二版实验

两次 2,400 张训练仅改变训练底图。固定随机种子、指尖位置、增强和混合验证集，模型结构相同。训练来源为 800 个指尖，验证 120 个，测试 240 个。训练包含 400 张无手指、1,600 张单指及 400 张叠加第二个指尖的图。混合版一半用 OSR，一半用程序排版。AdamW，学习率 0.003，批量 16，BCE + Dice，10 轮，种子 41。主模型验证最高为第 9 轮 94.58%，在低分辨率标签上计算。正式分割在原尺寸按页计算。仅一个随机种子，不能估计训练波动。

|方法|模板 IoU|OSR IoU|无手指 OSR 平均误报面积|
|---|---:|---:|---:|
|肤色规则|89.99% | 88.93% | 0.00%|
|原模型 V1|92.26% | 76.12% | 0.41%|
|纯模板对照|92.74% | 81.70% | 0.18%|
|混合背景 V2|93.09% | 82.96% | 0.21%|

- 背景逐页数据的两种底图各 240 张，使用相同的指尖和位置，四边各 60 张。OSR 留出的 24 张图仅来自 4 个文档编号，旧版已检查过这些背景。手指是合成的。无手指对照使用 24 张原始底图。
- 编号实验复用测试来源，每组两个指尖，四边各 30 组。按预设区域识别四位数。手指区 MAE 从单帧全区填补的 32.77 降至双帧的 9.47，117/120 组下降。OCR 完全匹配数为原始遮挡 0、单帧填补 0、双帧 68、干净原稿 89。遮挡外深色像素任一通道相对输入改变超过 30 的平均比例分别为单帧填补 0.36%、双帧 0.10%。不能推导整页识别率。
- 错版挑战中 60 组正确同页均通过。60 组可见位置仅改一个词，几何均通过，墨迹检查均拒绝。另一页正文的 60 组在几何阶段均被拒绝。隐藏改字中满足主图逐像素不变的 2 组都复制了错版。该检查无法证明来源一致。
- FairScan 实拍共 24 张，19 张正例上规则、V1、V2 平均 IoU 分别为 21.30%、6.25%、10.03%。5 张负例上 V2 都有误报，平均面积占 5.82%。轮廓是 AI 辅助目视粗标，缺少配对原稿，不能计算真实文字恢复率。事后探索取规则和网络的交集，平均 IoU 22.02%，召回率仅 40.79%。未用于默认自动推理。
- [V1 记录](BASELINE.md)对应原提交 dc78d9f。现在的 demo 默认加载 V2 并启用可见墨迹检查。代码接口保留原默认值，使用新版请显式调用 `recover(page, load("v2"), ref, check=True)`。

## 复现

需 curl 和完整数据源。运行训练会覆盖对应的 V2 权重，建议在新副本操作。使用已发布模型可跳过训练。数字评测需要系统命令 tesseract 和 eng 语言包，本次为 5.5.2。macOS Arial、字体回退、设备和计算库版本均会影响结果。

```bash
python fetch_assets.py
python fixtures.py
python prepare_v2.py
# 如需重训，Apple Silicon 用 python metal_v2.py
# CPU 可分别用 python train_v2.py 和 python train_v2.py --template
python eval_v2.py
python hidden_v2.py
python test_guard_v2.py
# 以下实拍核查另需课程包中的 real_annotations_v2.json
curl -fL https://github.com/pynicolas/fairscan-dataset/releases/download/v2.1/fairscan-dataset-v2.1.zip -o v2data/fair.zip
python real_v2.py v2data/fair.zip --images-dir v2data/real --all-images
python diagnose_v2.py v2data/fair.zip
```

在原始仓库快照中可运行 `python -m pip install pytest`、`python -m pytest -q` 检查数据隔离、参考保护、推理与权重指纹。若重训后替换权重，需同步重新生成评测文件。训练日志由脚本保存在 results/v2 下。

## 数据来源和边界

- [Ultralytics Hand Keypoints](https://docs.ultralytics.com/datasets/pose/hand-keypoints/) 以关节方向和 GrabCut 提取指尖。排除旧版文件名与相同文件哈希，随机抽 1,400 张，1,283 个通过面积筛选，保留 123 个不用。清单未按人物去重。
- [OSR](https://github.com/BingshuCV/DocumentShadowRemoval)，Wang 与 Chen，Local Water-Filling Algorithm for Shadow Detection and Removal of Document Images，Sensors 2020。按文档编号划为 15、4、4 个，目标底图 155、58、24 张。
- [FairScan v2.1](https://github.com/pynicolas/fairscan-dataset/releases/tag/v2.1)，pynicolas。原图、四角及本项目的手指粗标改编按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 共享。发布权重未使用 FairScan 拟合。分组微调仅用于探索，不发布折内模型。原始数据使用遵循各上游条款。
- 可选识边沿用 [SmartDoc](https://zenodo.org/records/1230218) 与 MobileNetV3。原始 SmartDoc 为视频，旧项目每 16 帧抽取一帧，共 1,625 帧，不计入本研究的手指样本。

旧版补充核查可运行 `python check_v1.py`。同页 623、626 的新版复测见 results/v2/legacy.csv。
