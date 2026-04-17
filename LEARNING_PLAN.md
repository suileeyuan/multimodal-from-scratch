# 多模态算法工程师学习计划

## 目标画像

目标岗位：大厂多模态算法工程师

目标能力：

- 扎实的数学、深度学习和 PyTorch 基础
- 同时具备 CV 和 NLP 两侧建模能力
- 能复现经典多模态模型并独立完成实验分析
- 能将学习过程沉淀为可展示的项目成果
- 能支撑简历表达、面试问答和项目深挖

## 学习原则

这份计划强调“边学边做”，不走纯看课路线。

每一个阶段都要在当前仓库中落下实际成果：

- 可运行代码
- 实验记录
- 论文或知识点总结
- 可写进简历的项目描述

## 阶段规划

### 第 1 阶段：补齐深度学习与 PyTorch 基础（第 1 个月）

学习重点：

- 线性代数、概率统计、微积分基础
- 反向传播、损失函数、优化器、正则化
- PyTorch 张量、自动求导、Dataset、Dataloader、训练循环
- 基础网络结构：MLP、CNN、RNN、Attention

仓库产出：

- `notes/fundamentals.md`
- `basics/linear.py`
- `basics/mlp.py`
- `basics/attention.py`
- `basics/train_mnist.py`

达标标准：

- 能独立写出训练与验证循环
- 能解释 SGD、Adam、BatchNorm、Dropout
- 能手写一个最小版 Attention

### 第 2 阶段：补齐视觉与 NLP 双基础（第 2 个月）

学习重点：

- 视觉方向：ResNet、ViT、数据增强、分类任务
- NLP 方向：Tokenizer、Embedding、Transformer、语言模型基础
- 评估指标：Accuracy、Precision、Recall、F1

仓库产出：

- `vision/resnet/`
- `vision/vit/`
- `nlp/tokenizer/`
- `nlp/transformer/`
- `experiments/stage2_baseline.md`

达标标准：

- 能讲清 ResNet 与 ViT 的主要差异
- 能理解 Transformer 的 encoder、decoder 和 self-attention
- 能完成一个视觉任务和一个文本任务的基础训练

### 第 3 阶段：进入多模态核心，复现 CLIP（第 3 个月）

学习重点：

- 图文双塔结构
- 对比学习与 InfoNCE loss
- 图像编码器与文本编码器的对齐方式
- Zero-shot 分类与图文检索

仓库产出：

- `multimodal/clip/README.md`
- `multimodal/clip/model.py`
- `multimodal/clip/dataset.py`
- `multimodal/clip/train.py`
- `multimodal/clip/eval.py`
- `experiments/clip_reproduction.md`

达标标准：

- 能讲清 CLIP 为什么有效
- 能解释正负样本构造与温度参数
- 能基于小数据集完成最小版图文对齐实验

### 第 4 阶段：理解 VLM，复现 BLIP/LLaVA 风格方法（第 4 个月）

学习重点：

- 视觉编码器与大语言模型的连接方式
- Projection 层与视觉 token 对齐
- Image Caption、VQA、Instruction Tuning
- 理解式模型与生成式模型差异

仓库产出：

- `multimodal/vlm/README.md`
- `multimodal/vlm/model.py`
- `multimodal/vlm/inference.py`
- `experiments/vlm_baseline.md`

达标标准：

- 能讲清 CLIP 和 LLaVA 的任务目标区别
- 能解释多模态输入是如何送入语言模型的
- 能完成一个最小图像描述或视觉问答 Demo

### 第 5 阶段：训练优化与工程化（第 5 个月）

学习重点：

- 混合精度训练
- 梯度累积
- LoRA / QLoRA
- 分布式训练基础
- 实验管理与可复现性

仓库产出：

- `experiments/training_recipes.md`
- `experiments/error_analysis.md`
- `multimodal/common/` 下的训练工具模块

达标标准：

- 能定位训练不收敛、过拟合、显存爆炸等问题
- 能解释 LoRA 的基本原理和应用场景
- 能把实验配置、结果和结论组织清楚

### 第 6 阶段：求职冲刺，做亮点项目（第 6 个月）

建议从下面方向中选 1 个做深：

- 图文检索系统
- 电商商品多模态理解
- OCR + 文档多模态理解
- 视频理解与视频问答
- 多模态 Agent 初步探索

仓库产出：

- 一个完整项目目录
- 项目 README
- 数据处理、训练、评估、推理全流程代码
- 简历项目描述
- 面试问答准备材料

达标标准：

- 项目能完整讲清问题定义、方案设计、实验过程和结果
- 能讲清你自己的贡献，而不是只会复述论文
- 代码仓库具备展示价值

## 每周节奏建议

如果你每周能投入 15 到 20 小时，可以按下面节奏推进：

- 2 天学基础理论和数学
- 2 天读论文或看优质课程
- 2 天写代码和做实验
- 1 天整理笔记、复盘问题、更新仓库

每周至少完成一项可见成果：

- 一篇笔记
- 一个模块实现
- 一次实验记录
- 一份论文总结

## 大厂面试重点

大概率会围绕下面几类问题展开：

- Transformer、Attention、LayerNorm、残差连接原理
- ViT、ResNet、CLIP、BLIP、LLaVA 的结构与差异
- 对比学习、生成式建模、对齐方式
- 训练技巧：学习率、batch size、warmup、mixed precision
- 工程能力：数据处理、分布式训练、显存优化、推理部署
- 项目深挖：为什么这么设计、指标为什么变化、失败原因是什么

## 简历导向建议

不要只写“学习了某某论文”，而要写成可量化项目成果：

- 复现了最小版 CLIP，实现图文对齐训练与 zero-shot 分类
- 搭建了图像描述或视觉问答原型，完成推理链路打通
- 在小规模数据集上完成实验，分析不同超参和模块设计的影响
- 沉淀训练框架、实验记录和错误分析文档

## 下一步执行顺序

建议直接从下面 4 件事开始：

1. 完成 `notes/fundamentals.md`，搭起基础知识骨架
2. 在 `basics/` 下手写 `linear.py`、`mlp.py`、`attention.py`
3. 完成一个最小训练脚本，比如 `train_mnist.py`
4. 第一个多模态项目直接选 CLIP，作为核心求职项目

## 评估自己是否达到可投递水平

满足下面条件时，基本可以开始投递：

- 能独立复现一个最小多模态模型
- 能解释主流多模态模型的核心原理
- 能展示至少 2 个像样的项目成果
- 能讲清实验设计、指标变化和问题定位过程
- GitHub 仓库结构清晰，文档和代码可读性较好
