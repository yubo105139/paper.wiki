[[_TOC_]]
# There is More than Meets the Eye: Self-Supervised Multi-Object Detection and Tracking with Sound by Distilling Multimodal Knowledge

论文作者：

Francisco Rivera Valverde, Juana Valeria Hurtado, Abhinav Valada
University of Freiburg
{riverav, hurtadoj, valada}@cs.uni-freiburg.de

## 论文的主要工作
本篇论文的主要工作是提出一种多模式蒸馏网络架构，下图是本论文的架构:

![](MM_DistillNet.media/framework.png)

教师网络主要有三个输入: RGB图/视频、深度图/视频、热像图/视频，经过预训练好的3个教师网络得到各个视频每帧图像的预测结果， 再通过nms算法(iou=0.5)将3个预测结果整合成一个预测结果，然后与学生网络（输入是音频图）的预测结果做focal loss。再就是提取学生网络和3个教师网络对应的中间特征做MTA(Multi-Teacher Alignment) loss，通过这两个loss将3个教师网络中信息蒸馏到学生网络中。

### 数据获取:

论文中的数据(3视频+1音频)获取工具如下图所示：

![](MM_DistillNet.media/data_collect.png)

### 解读架构:

论文使用的多模式蒸馏网络具体如下图所示：

![](MM_DistillNet.media/net.png)

作者主要是基于EfficientDet目标检测器来搭建的框架，MTA loss的对齐是针对EfficientNet backbone(教师网络和学生网络都是用的这个)的p3、p4、p5层，关于EfficientDet目标检测器(one-stage)可以参考如下链接：https://www.zhihu.com/column/p/96773680，这里就不再赘述。

MTA loss和focal loss的具体计算方式在论文3.3部分中有详细介绍。

简单来讲这套框架的作用就是将三个教师网络的针对视频中目标检测功能糅合蒸馏进学生网络中，使得学生网络能通过音频图来预测出视频中目标的位置，也就是说学生网络学的是一个**从音频图到目标位置的回归**。那么在推理阶段，就只用给出音频图，学生网络便能依据此预测出目标在视频中的位置。

## 实验结果

作者提出的方案得到的实验结果，表现远超同功能（通过音频预测对应视频中的目标位置）最先进网络(Stereo Sound Net)。

![](MM_DistillNet.media/result.png)


## 结论

对与视频小目标检测的任务而言，这篇论文提供了一种将音频信号作为输入来预测视频中的目标位置的新思路，如果任务有提供音频的可以试着借鉴论文中的思路。但是由于前提是需要预先训练好3组教师网络，意味着我们需要标记好的3组小目标的视频数据(RGB、深度、热像)，才能较好的复现论文中提出的方式。简而言之，虽然论文提出的思路比较有意思，但从前期数据获取的角度来看，不太好复现。

