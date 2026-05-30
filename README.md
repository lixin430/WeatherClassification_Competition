# WeatherClassification_Competition

这是一个用于“智海算法调优 / 天气图片分类比赛”的 PyTorch 工程模板。任务是输入天气场景图片，输出对应天气类别；比赛主要按 F1 分数评分，最终得分通常为 `F1 × 100`。当 F1 相同时，推理时间、内存占用、CPU/GPU 利用率和代码规范性也会影响排序。

工程默认使用轻量级 `MobileNetV3-Large`，兼顾准确率和推理速度；也可以在 `config.py` 中切换为 `mobilenet_v3_small`、`efficientnet_b0` 或 `resnet18`。

## 目录结构

```text
WeatherClassification_Competition/
├── README.md
├── requirements.txt
├── config.py
├── train.py
├── predict.py
├── evaluate.py
├── infer_speed_test.py
├── dataset.py
├── model.py
├── utils.py
├── data/
│   ├── train/
│   │   ├── class_0/
│   │   ├── class_1/
│   │   └── ...
│   ├── val/
│   │   ├── class_0/
│   │   ├── class_1/
│   │   └── ...
│   └── test/
│       ├── xxx.jpg
│       ├── xxx.png
│       └── ...
├── checkpoints/
├── outputs/
└── logs/
```

所有输出目录会由代码自动创建。工程不写死本机绝对路径，默认路径都从 `config.py` 读取。

## 环境安装

建议使用 Python 3.9 或更高版本。

```bash
pip install -r requirements.txt
```

如果比赛平台已经预装 PyTorch，可以先确认平台 CUDA 版本，再按平台说明安装对应版本的 `torch` 和 `torchvision`。

## 数据集放置格式

训练集和验证集默认使用 `ImageFolder` 格式：

```text
data/train/类别名/图片
data/val/类别名/图片
```

例如：

```text
data/train/sunny/001.jpg
data/train/rainy/002.jpg
data/val/sunny/101.jpg
data/val/rainy/102.jpg
```

测试集默认无标签，直接放图片：

```text
data/test/xxx.jpg
data/test/yyy.png
```

支持图片格式：`jpg`、`jpeg`、`png`、`bmp`。

## 训练

```bash
python train.py
```

训练过程会输出：

- `train loss`
- `val loss`
- `val accuracy`
- `val macro F1`

最佳模型按 `val macro F1` 保存到：

```text
checkpoints/best_model.pth
```

最后一轮模型保存到：

```text
checkpoints/last_model.pth
```

类别映射保存到：

```text
checkpoints/class_to_idx.json
```

训练日志保存到：

```text
logs/train_log.txt
```

## 验证

```bash
python evaluate.py
```

脚本会加载 `checkpoints/best_model.pth`，在验证集上计算：

- accuracy
- precision
- recall
- macro F1
- weighted F1
- confusion matrix

结果保存到：

```text
outputs/evaluate_result.txt
```

比赛主要看 F1，重点关注输出中的 `macro_f1`。

## 预测并生成提交文件

```bash
python predict.py
```

脚本会读取 `data/test/` 下所有图片，加载 `best_model.pth` 和 `class_to_idx.json`，生成：

```text
outputs/submission.csv
```

默认提交格式为：

```csv
image,label
xxx.jpg,sunny
yyy.png,rainy
```

如果比赛要求提交类别编号而不是类别名，把 `config.py` 中的：

```python
PREDICT_LABEL_MODE = "class_name"
```

改为：

```python
PREDICT_LABEL_MODE = "index"
```

如果现场提交列名不同，只需要修改 `predict.py` 里写入 CSV 的 `fieldnames` 和行内容。

## 推理速度测试

```bash
python infer_speed_test.py
```

脚本会随机生成 `224×224` 图片张量，测试：

- 单张图片平均推理时间
- batch 平均推理时间
- FPS

如果使用 GPU，会先 warmup 10 次。结果保存到：

```text
outputs/infer_speed.txt
```

## 修改类别数量

默认配置：

```python
AUTO_DETECT_NUM_CLASSES = True
NUM_CLASSES = 2
```

推荐保持 `AUTO_DETECT_NUM_CLASSES = True`，程序会根据 `data/train/` 下的类别文件夹自动识别类别数量。如果现场必须手动指定类别数，可以改为：

```python
AUTO_DETECT_NUM_CLASSES = False
NUM_CLASSES = 你的类别数
```

## 适配现场比赛路径

现场如果 Mo 平台或其他平台提供了不同路径，只需要改 `config.py`：

```python
TRAIN_DIR = Path("平台训练集路径")
VAL_DIR = Path("平台验证集路径")
TEST_DIR = Path("平台测试集路径")
```

如果希望继续保持相对路径，也可以写成：

```python
TRAIN_DIR = BASE_DIR / "new_data" / "train"
```

不要在多个脚本里散落修改路径。

## 关键配置项

常用比赛调参项都在 `config.py`：

- `MODEL_NAME`: 模型名称
- `USE_PRETRAINED`: 是否尝试使用预训练权重
- `BATCH_SIZE`: batch size
- `EPOCHS`: 训练轮数
- `LEARNING_RATE`: 学习率
- `IMAGE_SIZE`: 输入尺寸
- `USE_AMP`: 是否开启混合精度训练
- `LABEL_SMOOTHING`: label smoothing 强度
- `USE_WEIGHTED_LOSS`: 类别不均衡时是否启用加权 loss
- `FREEZE_BACKBONE_LAYERS`: 冻结 backbone 前几层
- `USE_TTA`: 预测时是否启用水平翻转 TTA

如果平台不能联网，`USE_PRETRAINED = True` 时也不会导致程序崩溃。模型会尝试加载 torchvision 预训练权重，失败后自动退回随机初始化并打印提示。

## 常见问题

### 1. 报错找不到训练集或验证集

请确认目录是 `ImageFolder` 格式：

```text
data/train/类别名/图片
data/val/类别名/图片
```

不要把所有训练图片直接放在 `data/train/` 根目录。

### 2. 预测时报错找不到 class_to_idx.json

请先运行：

```bash
python train.py
```

训练时会自动保存 `checkpoints/class_to_idx.json`。

### 3. 预测时报错找不到 best_model.pth

请先完成训练，或把已有最佳权重放到：

```text
checkpoints/best_model.pth
```

### 4. 现场类别数变化

优先保持：

```python
AUTO_DETECT_NUM_CLASSES = True
```

然后重新训练，程序会自动根据训练集类别文件夹更新类别数和类别映射。

### 5. F1 不高怎么办

可以优先尝试：

- 增大 `EPOCHS`
- 微调 `LEARNING_RATE`
- 切换 `MODEL_NAME`
- 开启或关闭 `USE_WEIGHTED_LOSS`
- 调整 `LABEL_SMOOTHING`
- 推理时开启 `USE_TTA`

比赛现场请只使用平台允许的数据，不要读取测试标签或使用违规外部数据。
