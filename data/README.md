# 数据目录说明

当前工程没有生成大量假数据。请把比赛平台提供的数据按下面格式放入本目录：

```text
data/
├── train/
│   ├── class_0/
│   ├── class_1/
│   └── ...
├── val/
│   ├── class_0/
│   ├── class_1/
│   └── ...
└── test/
    ├── xxx.jpg
    ├── xxx.png
    └── ...
```

如果现场路径不同，只需要修改 `config.py` 中的 `TRAIN_DIR`、`VAL_DIR`、`TEST_DIR`。
