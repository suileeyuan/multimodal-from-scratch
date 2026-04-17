# Basics

这一层目录用于完成多模态学习前的第一阶段基础训练。

当前包含：

- `linear.py`：手写最小线性层
- `mlp.py`：最小多层感知机
- `attention.py`：单头 self-attention 示例
- `train_mnist.py`：标准训练循环模板，当前使用模拟数据

## 运行方式

先安装依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

然后运行示例：

```bash
python3 basics/linear.py
python3 basics/attention.py
python3 basics/train_mnist.py
```

## 学习目标

通过这几个文件先掌握下面几件事：

- `nn.Module` 如何组织参数和前向计算
- 输入输出张量 shape 如何变化
- 训练循环的标准写法
- attention 的核心计算逻辑

## 下一步建议

建议你接下来做两件事：

1. 把 `train_mnist.py` 从模拟数据替换成真实 MNIST
2. 在 `attention.py` 基础上扩展成 multi-head attention
