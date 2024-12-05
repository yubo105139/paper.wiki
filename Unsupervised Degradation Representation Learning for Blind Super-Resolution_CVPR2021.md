## Unsupervised Degradation Representation Learning for Blind Super-Resolution

论文 | https://arxiv.org/abs/2104.00416

代码 | https://github.com/LongguangWang/DASR



**核心**:

学习退化表示,而不是明确估计核的数值. 基于退化表示, 预测卷积核和特征通道调制系数.



针对问题:

通常用退化估计来解决blindSR任务, 但是退化估计方法通常很耗时，并且可能由于较大的估计误差而导致 SR 失败。

提出了一种无监督的退化表示学习方案，用于无显式退化估计的blindSR。具体来说，**学习抽象的表征来区分表征空间中的各种降质，而不是像素空间中的明确估计。**

提出了一个退化感知 SR (DASR) 网络，它可以根据学习到的退化表示灵活适应各种退化。 



### 主要内容

#### 退化表示学习

> 目标是学习一个“好的”抽象表示来区分特定的退化与其他退化，而不是明确地估计退化。
>
> 不需要多次迭代, 一次推导得到有判别性的表达.
>
> 不需要来自真值退化的监督，并且可以以无监督的方式进行.

假设,来自同一张图的patch退化相同, 不同图的patch退化不同.

给一个image patch 作为query, 与该query来自同一张图的patch为 positive samples ,反之为negative samples.

![image-20211008164010592](Unsupervised Degradation Representation Learning for Blind Super-Resolution_CVPR2021.assets/image-20211008164010592.png)



将query 以及 positive and negative patches进行encode, 使用一个6层的卷积网络 得到退化表示.

将得到的表示进一步馈送到两层多层感知器 (MLP) 得到 x、x+ 和 x -。 鼓励 x 与 x + 相似，而与 x− 不同。

**训练过程:**

B个LR图, 代表着B种不同的退化.

先随机选一个LR, 然后从每张LR图中 随机切两个 patch 得到2B 个patch,2B个patch使用退化encoder进行编码.

![image-20211008165328979](Unsupervised Degradation Representation Learning for Blind Super-Resolution_CVPR2021.assets/image-20211008165328979.png)

#### 退化感知SR网络

DASR网络结构:

通过退化表示R , 来预测卷积核w和调试系数v. 从而使DASR 可以很好地利用退化信息来适应特定的退化。 

![image-20211008165528739](Unsupervised Degradation Representation Learning for Blind Super-Resolution_CVPR2021.assets/image-20211008165528739.png)

**DASR 网络**

类RCAN结构, 5个RG 堆叠,  每个RG 由5个DA block组成.



**DA block部分**

退化表示 R , 经过两个FC 全连接层和一个reshape 层,  得到一个卷积核 w(Cx1x3x3).  输入的特征F, 经过一个w 的depth-wise 卷积和一个1*1卷积得到特征F1. 

还学习根据退化表示生成调制系数，以执行通道特征适应。下面的分支 R输入后经过两个FC层和一个sigmoid层 得到 通道调制系数v,  v 对输入的F 进行通道加权, 最后F1 和F2 相加 送到后续网络层得到最终的特征F_out 



其和IKC 等都表示:

针对SRMD的搞法, 由于退化表示和图像特征之间的域差距,直接使用卷积将它们concat作为一个整体处理会引入干扰. 将退化核 和特征图分别进行了不同的处理后融合.



#### 优化目标



![image-20211008174310883](Unsupervised Degradation Representation Learning for Blind Super-Resolution_CVPR2021.assets/image-20211008174310883.png)

L_sr为L1 loss



#### 训练

**数据集**

训练数据:DIV2K 800, Flickr2K 2650 

测试数据:Set5, Set14 , B100 and Urban100

**训练数据生成**

首先仅使用各向同性高斯核对我们的网络进行无噪声退化训练。 对于×2/3/4 SR，核宽度σ的范围分别设置为[0.2,2.0]、[0.2,3.0]和[0.2,4.0], 合成LR 图用于训练.

然后使用各项异性高斯核加噪声, 生成更一般的退化图



**训练过程**

假设batch为32, 先随即选32个HR图, 进行数据增强随即旋转翻转.

再随机 从设置的核范围中进行选取32个高斯核, 生成LR图.

从每个LR中 得到两个patch, 得到64个 48*48的patch.

使用上面的L_degrad对网络进行优化.



**网络训练过程**

先train degradation encoder , L_degrad 损失, 100个epoch.  60个epoch后lr 由 10-3 降到 10-4

然后训练整个网络500个epoch, 初始lr 为10-4  每125个epoch减半.



