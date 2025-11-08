# Transformer Translation Implementation

从零实现的Transformer模型，用于英德翻译任务，基于IWSLT2017数据集。

## 项目特点

- Multi-Head Self-Attention
- Position-wise Feed-Forward Networks
- 残差连接 + Layer Normalization
- 正弦位置编码
- Encoder-Decoder架构
- 梯度裁剪 & AdamW优化器
- 学习率预热调度
- 训练可视化

## 快速开始

### 环境配置

```bash
# 创建conda环境
conda create -n transformer python=3.10
conda activate transformer

# 安装依赖
pip install -r requirements.txt
```

### 训练模型
```bash
# 使用默认配置训练
bash scripts/run.sh

# 或直接运行
python src/train.py
```

### 重现实验
```bash
# 设置随机种子确保可重现性
PYTHONPATH=src python src/train.py --seed 42
```

### 项目结构
```bash
transformer-midterm/
├── src/                # 源代码目录
│   ├── model.py        # 模型核心模块（Transformer全架构）
│   ├── data_loader.py  # 数据加载与预处理
│   ├── utils.py        # 工具函数（种子设置、日志保存等）
│   ├── train.py        # 基线模型训练脚本
│   ├── ablation_experiments.py # 消融实验脚本
│   └── clean_translator.py # 翻译测试与BLEU评估
├── configs/            # 配置文件
│   └── base.yaml       # 超参数配置
├── scripts/
│   └── run.sh          # 一键运行脚本
├── checkpoints/        # 模型保存目录
├── logs/               # 训练日志目录
├── data/               # 数据集目录
├── requirements.txt    # 依赖库列表
└── README.md           # 项目说明
```
