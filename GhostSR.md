[[_TOC_]]
# GhostSR: Learning Ghost Features for Efficient Image Super-Resolution

论文链接：https://arxiv.org/abs/2101.08525

# 论文的主要思想

作者认为在深度神经网络中，通常会包含丰富甚至冗余的特征图。因此作者提出通过一种操作使得通过更少的计算量从而得到大量的相似特征图。该思想来源于**GhostNet: More Features from Cheap Operations (CVPR 2020 Oral)**。文中所用操作为SIFT位移操作。

# 主要内容

## 算法流程

输入。成对的训练数据；预先训练好的常规卷积模型；选定的要压缩的层。

输出。一个训练有素的轻型GhostSR网络。

1：对需要压缩的第一个卷积层进行聚类（公式7），然后选择每个聚类中的本征滤波器（公式8）。

2：计算其他层的特征进行聚类 (公式9，7)，并选择本征滤波器(公式8)。

3：将预训练模型中的相应权重分配给本征滤波器$`W^I`$

4：重复

​	5：输出由$`W^I`$卷积得到的本征特征$`I`$。

​	6：通过softmax函数计算移位操作的转换代理软权重$`S(W^{'})`$。(公式3，4）

​	7：根据$`S(W^{'})`$计算移位操作的one-hot权重W。(公式5，2)

​	8：输出基于I的由$`detach(W-S(W^{'}))+S(W')`$卷积而成的幽灵特征G。

​	9：前馈串联特征。Y =[I, G]。

​	10：通过标准反向传播计算$`W^I`$和$`W^{'}`$的梯度，并通过Adam同时更新$`W^I`$和$`W^{'}`$。

11：直到收敛

## 算法细节

![](./GhostSR.media/3.png)

设幽灵特征占比为$`\lambda`$ ,因此每层存在$`(1-\lambda)c_0`$本征特征和$`\lambda c_0`$的幽灵特征。并通过常规卷积生成本征特征$`I\in \R^{(1-\lambda)c_0 \times h \times w}`$，对于幽灵特征$`G\in \R^{\lambda c_0 \times h \times w}`$ 通过基于$`I`$的移位操作来生成它，因为移位运算消耗低，而且还有很多优点，即更多的纹理信息和更大的感受野。
```math
G_{y,x,c1}=\sum_{i=0}^{2d+1}\sum_{j=0}^{2d+1}I_{y+i-d-1,x+j-d-1,c_2}W_{i,j}​\tag{1}
```
其中$`i_0-d-1,j_0-d-1`$为偏移量，即特征图上位置改变量。$`1<=i_0<=2d+1,1<=j_0<=2d+1`$。$`c_1,c_2`$是幽灵特征的通道数和本征特征的相应通道数。
```math
W_{i,j}=\begin{cases} 1 & \text {if $i=i_0$ and $j=j_0$,} \\ 0, & \text{otherwise.} \end{cases}​\tag{2}
```
最后，我们对本征特征与幽灵特征进行concat得到完整输出![[公式]](https://www.zhihu.com/equation?tex=Y+%3D+%5BI%2C+G%5D)。相比原始的卷积操作，所提方法的计算量直接减少![[公式]](https://www.zhihu.com/equation?tex=%5Clambda)比例，且shift操作是无flops的。更重要的是，结合高效的CUDA实现，所提方法可以带来显著的GPU端推理加速。

![](./GhostSR.media/2.png)

公式1中的移位操作可以看作是深度卷积的一个特例，其中只有一个权重为1，其他的为0。为了在训练过程中灵活地调整本征特征的偏移量，我们建议使偏移权重W可学习。然而，W中的one-hot使我们很难优化权重。我们利用Gumbel-Softmax技巧来解决这个问题。
```math
N_{i,j}=-log(-log(U_{i,j}))\times\alpha^{t-1}​\tag{3}
```
其中$`U_{i,j}～U(0,1)`$,N选取于服从指数衰减的Gumbel分布中随机取样的，t为训练的epoch。$`alpha`$为指数分布的超参。
```math
S(W_{i,j}^{’})=\frac{e^{(W_{i,j}^{’}+N_{i,j})/\tau}}{\sum_{i=0}^{2d+1}\sum_{j=0}^{2d+1}e^{(W_{i,j}^{’}+N_{i,j})/\tau}}​\tag{4}
```

```math
i_0,j_0=argmax_{i,j}S(W_{i,j}^{’})​\tag{5}
```

前向传播时，W可以通过公式2获取，在反向传播时，通过公式4的偏导数，近似代替w的导数。
```math
\frac{{\rm \partial}W}{{\rm \partial}W^{'}}=\frac{{\rm \partial}S(W_{i,j}^{’})}{{\rm \partial}W^{'}}​\tag{6}
```
对于预训练的SR模型，我们的目标是用移位操作取代产生冗余特征的卷积滤波器。然而，对于网络中的某一层，并不清楚哪一部分是本征特征，哪一部分是幽灵特征。我们通过将预训练模型中的滤波器逐层聚类来解决这个问题，并将与聚类中心点接近的滤波器产生的特征作为本征特征。特别是，我们使用聚类方法，例如k-means，来生成具有高群组间距离和低群组内距离的群组。我们将所有卷积过滤器的权重向量化 $`[s_0,c_i,s,s] \to [s_0,s_i\times s \times s]`$，从而产生$`{f_1,f_2,\dots,f_{c_0}}`$向量。我们的目标是将所有的权重核划分为$`(1-λ)c_0`$组$`G = {G1, G2, ..., G(1−λ)co}`$，一个聚类中的任何一对点都应该尽可能地接近。
```math
\min_{G}\sum_{k=1}^{(1-λ)c_0}\sum_{i \in G_k}||f_i-\eta_k||_2^2​\tag{7}
```
这里$`\eta_k`$表示$`(1-λ)c_0`$组中k组的聚类中心。
```math
I_{i,j}=\begin{cases} i \in G_k & \text {if $|G_k|=1$} \\ arg min_{i \in G_k}||f_i-\eta_k||_2^2, & \text{otherwise.} \end{cases}​\tag{8}
```
I = {I1,I2, · · · ,I(1−λ)co}表示本征特征组。

![](./GhostSR.media/1.png)
```math
F^‘ \leftarrow F^‘[:,I,:,:]​\tag{9}
```
通过位置索引返回原来的滤波器核位置。



其在Python中的实现：

sift操作

https://zhuanlan.zhihu.com/p/312348288

Depthwise Convolution

```python
torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1,bias=True)
```

其中，输入输出，核的size，步长，...，groups就是实现depthwise conv的关键，默认为1，意思是将输入分为一组，此时是常规卷积，当将其设为in_channels时，意思是将输入的每一个通道作为一组，然后分别对其卷积，输出通道数为k，最后再将每组的输出串联，最后通道数为in_channels*K。

最后总结下，要实现depthwise conv，就将groups设为in_channels，同时out_channels也设为与in_channels相同。然后再加上1X1卷积。

## 实验结果

![](./GhostSR.media/4.png)

上表表示ShostSR操作对超分模型进行改进后，参数量变化，以及在各个测试集上的性能表现。结果可以看出，参数量减少一半，模型性能并没有多少下降。

![](./GhostSR.media/5.png)

上表表示在相似的浮点运算预算下GhostSR与剪枝、Depthwise等的性能与效果对比，设置是 3×512×5123×512×512 图像和单个NVIDIA V100 GPU计算浮点运算和延迟。

# 论文可以借鉴的点

1、可以通过该操作对模型进行压缩。（论文代码没有开源）

2、将常规的卷积通过分组卷积替换。

3、论文的思想可以借鉴。

4、可以通过聚类思想，完成通道选取，裁剪掉重复聚类族的通道，保留核心通道。