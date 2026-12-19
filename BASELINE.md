# 文档去手指遮挡

以可见的同页像素修复被手指挡住的文字。FingerNet 预测手指区域，OpenCV 完成同页配准，无法核实的像素保留在成品并在掩膜中标记。本项目不使用生成式补字。

## 本地演示

建议 Python 3.11 或 3.12。安装依赖后，运行示例无需联网，也无需下载训练集。

```bash
git clone https://github.com/LETIAN-XU/document-finger-removal.git
cd document-finger-removal
python -m pip install -r requirements.txt
python demo.py
```

用浏览器打开 http://127.0.0.1:8765 。服务只绑定本机。用 Ctrl+C 结束。

1. 选择合成样例 623，点击“运行去遮挡”，切换分割掩膜和单帧填补预览。预览可擦掉字，右侧保守成品才是下载结果。
2. 勾选“使用同页参考”，再次运行。绿色为从另一帧补回的像素。检查左侧第二行开头，下载成品 PNG。
3. 选择 626，运行并查看未恢复区域。两帧的手指部分重叠，白色掩膜提示未核实区域。
4. 可导入自己的单张照片或同一页的两张照片。示例为正视页，原始斜拍可勾选“先拉正纸页”。避免使用不同内容或不同版本的参考图。程序无法保证识别所有错误配对。

示例来自可复现的合成测试页，手指纹理来自公开数据。运行时不读取真值图。视频中的补充实拍取自 [DocScanner 48_1](https://github.com/fh2019ustc/DocScanner/blob/main/distorted/48_1%20copy.png)，可另行下载，用“导入原图”和“先拉正纸页”重现。弯折与底边持纸超出训练分布，该例仅定性观察。

## 训练与评测

`finger.py` 定义网络及修复逻辑，`demo.py` 和 `index.html` 提供交互界面。`scan.py` 和 `networks.py` 保留扫描前处理，主实验直接使用正视图。附带已训练权重。以下命令可在新副本中重训，需 curl、网络和足够磁盘空间，训练会覆盖权重。

```bash
python fetch_assets.py
python fixtures.py
python train_finger.py
python evaluate_finger.py
```

[Ultralytics Hand Keypoints](https://docs.ultralytics.com/datasets/pose/hand-keypoints/) 的 140 张照片由 `data/hands/sources.txt` 指定。下载脚本取得上游完整压缩包并提取选用的图片和关键点。遵循上游数据的适用条款。关键点定位、GrabCut 前景分割及面积筛选得到 134 个指尖。按原图文件名排序，前 51 个训练，接下来的 16 个验证，末 67 个测试。同一原图不跨组，未按人物身份去重。macOS 实验使用 Arial，其他系统的字体回退、OpenCV 或 PyTorch 版本会影响结果。

- 306 张训练图中 31 张为无手指负样本，其他含手指和光斑。16 张验证图选权重。测试取种子 620 到 679，共 60 组主图和参考图，测试只叠加手指，不加光斑。正视页均为同一排版模板，不能代表任意版式。
- 输入为 RGB 180×128，双层卷积编码，通道 8、16、32。两次上采样与跳连，输出单通道。29,921 个可训练参数，BCE 加 Dice 损失，AdamW，学习率 0.003，批量 12，16 轮，种子 41。
- 以阈值 0.5 得到手指掩膜。修复时额外膨胀，故界面所示补回与待复核面积不一定加总为原分割面积。配准采用 SIFT 和 RANSAC，拒绝匹配过少、分布过窄或形变过大的参考，仍可能错位。页边空白根据可见墨迹推测，可能误伤边缘文字。
- 逐页取平均。分割 IoU 从肤色规则的 86.95% 提升至 92.64%。真值手指区 RGB MAE 为输入 94.05、单帧保守 51.73、单帧纹理填补 10.74、双帧保守 9.22。双帧在 50/60 页优于纹理填补。
- 30 页的手指真值区域内有深色笔画（干净图 RGB 三个通道最大值低于 130）。只比较这些笔画像素，单帧填补 MAE 为 126.90，双帧为 36.25。该指标不等同于 OCR 正确率。
- [训练日志](results/history.json)、[逐页数据](results/test.csv)、[汇总](results/metrics.json)。代码与权重用于教学研究，实拍泛化尚未充分验证，重要文件须核对原件。

原扫描分支使用 [SmartDoc](https://zenodo.org/records/1230218)、[torchvision MobileNetV3](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) 和 [OSR](https://github.com/BingshuCV/DocumentShadowRemoval)。手指主实验不需要原始扫描视频。
