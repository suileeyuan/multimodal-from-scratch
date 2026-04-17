# Fundamentals

这份笔记面向多模态算法工程师的第一阶段准备，目标不是追求一次学全，而是先建立后续做项目必需的知识骨架。

## 1. 数学基础

优先补下面几类内容：

- 线性代数：向量、矩阵乘法、转置、特征值、SVD
- 概率统计：条件概率、期望、方差、最大似然估计
- 微积分：偏导数、链式法则、梯度
- 优化基础：凸优化直觉、梯度下降、学习率

学习要求：

- 能理解梯度为什么能指示参数更新方向
- 能手推一层线性层和激活函数的反向传播
- 能看懂常见 loss 的数学形式

## 2. 深度学习核心

必须熟悉的概念：

- 前向传播与反向传播
- 训练集、验证集、测试集
- 损失函数：MSE、Cross Entropy
- 优化器：SGD、Momentum、Adam、AdamW
- 正则化：Weight Decay、Dropout、Early Stopping
- 归一化：BatchNorm、LayerNorm

重点理解：

- 为什么模型会过拟合
- 为什么需要验证集而不是只看训练损失
- 为什么不同优化器收敛速度和稳定性不同

## 3. PyTorch 训练流程

至少要能够独立写出下面流程：

1. 定义数据集和 `DataLoader`
2. 定义模型
3. 定义 loss 和 optimizer
4. 编写训练循环
5. 编写验证循环
6. 保存模型和记录指标

建议先熟悉这些 API：

- `torch.Tensor`
- `torch.nn.Module`
- `torch.nn.Linear`
- `torch.utils.data.Dataset`
- `torch.utils.data.DataLoader`
- `torch.optim.AdamW`

## 4. 视觉基础

多模态岗位通常要求你至少具备扎实的视觉建模基础。

先掌握：

- 图像表示方式：`C x H x W`
- 卷积、池化、感受野
- 经典结构：LeNet、VGG、ResNet
- Vision Transformer 的 patch embedding 思想
- 数据增强：随机裁剪、翻转、归一化

重点理解：

- CNN 为什么对局部模式有效
- ResNet 为什么能训练更深
- ViT 为什么可以把图像转成 token 序列

## 5. NLP 基础

多模态工程师不能只懂视觉，也要懂文本建模。

先掌握：

- 分词与 tokenizer
- embedding
- self-attention
- positional encoding
- encoder 和 decoder 区别

重点理解：

- self-attention 如何建模序列依赖
- 为什么 Transformer 能替代传统 RNN
- 文本特征为什么可以和图像特征对齐

## 6. Transformer 是核心中的核心

多模态模型里最值得反复理解的模块就是 Transformer。

最少要讲清楚：

- Query、Key、Value 的作用
- attention score 如何计算
- softmax 为什么要除以 `sqrt(d_k)`
- multi-head attention 带来了什么
- residual + layer norm 的作用

如果这些讲不清，后面看 CLIP、BLIP、LLaVA 会很吃力。

## 7. 多模态第一站：CLIP

建议把 CLIP 当成第一个核心项目，因为它刚好连接视觉、文本和对比学习三块能力。

先建立下面认知：

- 图像编码器提取视觉特征
- 文本编码器提取文本特征
- 两个模态投影到同一语义空间
- 用对比学习拉近正样本、拉远负样本

做 CLIP 时重点关注：

- batch 内负样本构造
- temperature 参数
- 图文相似度矩阵
- zero-shot 分类方法

## 8. 第一阶段验收标准

完成第 1 阶段时，你应该能做到：

- 用 PyTorch 写出最小训练脚本
- 解释线性层、MLP、attention 的计算逻辑
- 看懂一个中小型模型的训练代码
- 能开始动手做最小版 CLIP

## 9. 推荐执行顺序

按下面顺序推进更稳：

1. 线性代数和反向传播
2. PyTorch 基本 API 和训练循环
3. 手写 `Linear`、`MLP`、`Attention`
4. 做一个最小分类任务
5. 再进入多模态项目
