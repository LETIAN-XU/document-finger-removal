# 单张文档照片自动去手指

上传一张书页或文档，程序自动定位页边手指、修补纸面，并提供扫描增强。蓝色笔画代表推测或同页匹配，引用文字前请核对原件。图像在本机处理，无需手动画掩膜。

**[完整 Demo 视频（MP4）](demo.mp4)** · [直接下载](https://raw.githubusercontent.com/LETIAN-XU/document-finger-removal/main/demo.mp4)

本机 Chrome 实际运行录屏，Playwright 自动操作并录制浏览器页面，保留推理等待，未用 AI 生成视频画面。先导入合成页 overlap.png，再运行左侧遮字示例 page.png。录屏展示处理范围、掩膜、纸面、文字、扫描与下载。两个输入是可重复测试的合成文档，未使用私人照片。

## 运行

建议 Python 3.11 或 3.12。进入仓库根目录，在 macOS 或 Linux 运行以下命令。Windows 可使用 .venv\Scripts\activate 激活环境。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo_v6.py --port 8767
```

浏览器打开 http://127.0.0.1:8767/ 。仓库包含三个分割权重。无 OCR 时可去手指和修补纸面。**复现视频中的英文匹配**需要 Tesseract 和 eng 语言包（macOS 可用 brew install tesseract，Ubuntu 可用 sudo apt install tesseract-ocr tesseract-ocr-eng）。可用 tesseract --list-langs 核实。输入 JPG 或 PNG，最多 1600 万像素，长边超过 2400 会缩小。

中文推测可选。在启动服务前运行以下命令，首次联网下载约 412 MB 的 [中文 BERT](https://huggingface.co/google-bert/bert-base-chinese) 并校验摘要。macOS 配有 swiftc 时会编译 Vision OCR，其他环境需 Tesseract chi_sim 和中文字体。缺少依赖时部分功能会跳过。

```sh
python -m pip install 'transformers==4.57.6' safetensors
python setup_v5.py
python demo_v6.py --port 8767
```

## 方法与证据

- finger.py 中的浅层 U-Net 从零训练，使用 2,400 张合成输入。edge_v3.py 使用 ImageNet 预训练 MobileNetV3-Small。冻结分支训练于 1,600 张合成输入，另一分支独立从预训练权重起步，在 68 张 MIDV-500 实拍帧上微调末两个所用模块和分割头。两组合成数据共享来源。
- auto_v5.py 综合三个模型、页边位置、颜色和形状，保护可见笔画并估计局部纸色。context_v5.py、words_v6.py 分别处理中文上下文与英文同页字形。document_v6.py 负责几何、光照与清晰度。推理入口为 demo_v6.py。
- 25 张留出遮挡帧上，多尺度冻结与部分解冻的平均 IoU 分别为 63.00% 和 73.75%。这批数据参与模型比较，指标仅描述分割分支。
- 冻结程序后，123 个留出指尖分别叠加在 123 张新文档底图上。平均覆盖 88.50%，95/123 同时满足覆盖至少 90%、遮挡区 RGB 平均绝对误差至少减半、区域外变化超过 30 的像素占比低于 0.5%。无手对照有 7/123 触发修补。这些数值仅评估受控合成输入的纸面阶段。真实书页没有配对原稿，无法据此推断文字正确率。
- 手掌大面积遮挡、指尖远离页边、彩色插图或阴影可能引起漏检或误擦。保留原件，重要文档请重新拍摄。

## 复核

运行 python -m pip install pytest 后执行 python -m pytest -q test_auto.py test_v6.py 。训练和历史对照见 [实验说明](experiments.md)，其中旧界面和双图模式仅供研究比较，当前演示使用上面的单图入口。仓库不分发原始数据集、私人照片或逐样本标注，完整实拍训练需要自行准备数据和掩膜。

参考 [Folio Scanner](https://github.com/dancarter10/folio-scanner) 的页边连通与纸色估计思路、[retype](https://github.com/StarkAg/retype) 的字形复用思路。当前默认修复不使用 [LaMa](https://github.com/advimman/lama)。公开数据来自 Ultralytics Hand Keypoints、OSR、MIDV-500 和 Wild-OmniDocBench，各来源遵循原有许可。
