#!/bin/bash

# 设置Python路径
# export PYTHONPATH=$PYTHONPATH:src

# 创建必要的目录
mkdir -p data checkpoints logs results

# echo "检查IWSLT2017数据集..."
# 验证数据
# CUDA_VISIBLE_DEVICES=1 python scripts/validate_data.py

echo "开始Transformer模型训练..."
echo "语言对: 德语 -> 英语"

# 设置随机种子以确保可重现性
SEED=42
echo "随机种子: $SEED"

# 运行训练脚本
CUDA_VISIBLE_DEVICES=2 python src/ablation_experiments.py

echo "训练完成！"
echo "结果保存在 ./results/ 目录"
echo "模型检查点保存在 ./checkpoints/ 目录"