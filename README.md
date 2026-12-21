# 单张文档照片自动去手指与文字修复

[打开本机演示页](http://127.0.0.1:8768/)　·　[下载完整实录 MP4](https://github.com/LETIAN-XU/document-finger-removal/releases/download/v7-demo/demo.mp4)　·　[原始 MOV 与视频说明](demo/)　·　[运行说明](#运行)

先在自己的电脑上启动下方服务，再点击「打开本机演示页」。GitHub 只托管代码和视频，演示页使用访问者本机的 Python 进程。照片只在本机处理，无需传到 GitHub。

点击「导入照片并自动处理」，选择 JPG 或 PNG。切换「处理范围」可查看各处遮挡编号。程序按区域列出疑似缺口、估计字数、识别上下文以及是否补入。蓝色笔画代表推测或同页匹配，棕色候选仅供核对。可以分别下载纸面、补字和扫描增强结果。请保留原件。

## 运行

建议 Python 3.11 或 3.12。进入仓库根目录，在 macOS 或 Linux 运行以下命令。Windows 可使用 .venv\Scripts\activate 激活环境。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo_v7.py --port 8768
```

浏览器打开 http://127.0.0.1:8768/ 。仓库包含三个分割权重。无 OCR 时可去手指和修补纸面。**英文同页匹配**需要 Tesseract 和 eng 语言包（macOS 可用 brew install tesseract，Ubuntu 可用 sudo apt install tesseract-ocr tesseract-ocr-eng）。可用 tesseract --list-langs 核实。输入 JPG 或 PNG，最多 1600 万像素，长边超过 2400 会缩小。

中文推测可选。在启动服务前运行以下命令，首次联网下载约 412 MB 的 [中文 BERT](https://huggingface.co/google-bert/bert-base-chinese) 并校验摘要。macOS 配有 swiftc 时会编译 Vision OCR，其他环境需 Tesseract chi_sim 和中文字体。缺少依赖时部分功能会跳过。

```sh
python -m pip install 'transformers==4.57.6' safetensors
python setup_v5.py
python demo_v7.py --port 8768
```

## 方法与证据

- finger.py 中的浅层 U-Net 从零训练，使用 2,400 张合成输入。edge_v3.py 使用 ImageNet 预训练 MobileNetV3-Small。冻结分支训练于 1,600 张合成输入，另一分支独立从预训练权重起步，在 68 张 MIDV-500 实拍帧上微调末两个所用模块和分割头。两组合成数据共享来源。
- auto_v5.py 综合三个模型、页边位置、颜色和形状，保护可见笔画并估计局部纸色。multi_v7.py 给遮挡区域编号并保留附近残笔。context_v7.py 读取同行和下一行，结合字距、栏宽估计缺口。glyphs_v7.py 复核同页范字并对齐原始残笔。words_v6.py 处理英文匹配。document_v6.py 负责几何、光照与清晰度。推理入口为 demo_v7.py。
- 25 张留出遮挡帧上，多尺度冻结与部分解冻的平均 IoU 分别为 63.00% 和 73.75%。这批数据参与模型比较，指标仅描述分割分支。
- 固定分割和基础纸面模块后，123 个留出指尖分别叠加在 123 张新文档底图上。平均覆盖 88.50%，95/123 同时满足覆盖至少 90%、遮挡区 RGB 平均绝对误差至少减半、区域外变化超过 30 的像素占比低于 0.5%。无手对照有 7/123 触发修补。这些数值仅评估单指受控合成输入的基础纸面阶段，不含多指分组或补字。真实书页没有配对原稿，无法据此推断文字正确率。
- 手掌大面积遮挡、指尖远离页边、彩色插图或阴影可能引起漏检或误擦。保留原件，重要文档请重新拍摄。

## 多指与补字的适用范围

一张三指实拍中，程序找到 3 个遮挡区域，右侧和底部共 5 个疑似文字缺口，左下方未定位到正文。程序用下行的文字和同页范字补入“三角形”的部分笔画。长缺口只在有并列句式时提示可能的开头。区域编号来自连通块，手指相连时可能合并，阴影和弯曲书页也会影响估计。

在 8 条另拟的已知原文短句上，输入规整的人工掩膜，字数估计全部吻合，展示了 3 个建议，仅 1 个与原文完全一致，未自动写入。该小测试不衡量真实去手指准确率。不能用推测结果替代原始材料。

## 复核

运行 python -m pip install pytest 后执行 python -m pytest -q test_auto.py test_v6.py test_v7.py 。训练和历史对照见 [实验说明](experiments.md)，其中旧界面和双图模式仅供研究比较，当前演示使用上面的单图入口。仓库不分发原始数据集、私人照片或逐样本标注，完整实拍训练需要自行准备数据和掩膜。

参考 [Folio Scanner](https://github.com/dancarter10/folio-scanner) 的页边连通与纸色估计思路、[retype](https://github.com/StarkAg/retype) 的字形复用思路。当前默认修复不使用 [LaMa](https://github.com/advimman/lama)。公开数据来自 Ultralytics Hand Keypoints、OSR、MIDV-500 和 Wild-OmniDocBench，各来源遵循原有许可。

中文处理参考 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)、[ILM](https://github.com/chrisdonahue/ilm) 和 [pycorrector](https://github.com/shibing624/pycorrector) 的阅读顺序、双向上下文与候选筛选思路。本机使用 Vision 或 Tesseract 以及预训练中文 BERT。
