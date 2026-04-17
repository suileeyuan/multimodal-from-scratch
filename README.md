# multimodal-from-scratch

面向大厂多模态算法工程师岗位的从零到一学习与项目仓库。

## 目标

这个仓库不只用来记笔记，也用来沉淀可写进简历的项目成果：

- 补齐深度学习、CV、NLP、多模态基础
- 复现经典多模态模型，如 CLIP、BLIP、LLaVA
- 形成可展示的训练代码、实验记录和项目总结
- 为算法岗笔试、面试和项目表达做准备

## 建议使用方式

按照 [LEARNING_PLAN.md](/Users/macmini/Downloads/multimodal-from-scratch/LEARNING_PLAN.md) 分阶段推进。

每个阶段都至少产出一类内容：

- 笔记
- 代码
- 实验记录
- 项目总结

## 仓库结构

```text
.
├── basics/         # 手写基础模块与训练脚本
├── vision/         # 视觉基础模型
├── nlp/            # NLP 基础模型
├── multimodal/     # 多模态核心项目
├── experiments/    # 实验记录与结果分析
├── notes/          # 学习笔记与论文总结
└── resume/         # 简历项目提炼与面试准备
```

## 当前建议

第一步先完成：

1. PyTorch 基础训练流程
2. Transformer 核心机制理解
3. 第一个多模态项目：最小版 CLIP
