## Exploring Sparsity in Image Super-Resolution for Efficient Inference(CVPR2021)

 使用稀疏mask实现SR网络模型的压缩。

## 核心思想

空间mask 定义图像的重要区域， 通道 mask 学习标记那些“不重要”区域中的冗余通道。这样在减少计算的同时保持了超分效果。achieves state-of-the-art performance with 41%/33%/27%FLOPs being reduced for ×2/3/4 SR。



提出了SMSR(Sparse Mask SR network)网络，一个用于SR的压缩网络（很奇怪的是其主干网络部分就是一个计算mask提取有用特征的网络）。



## 总的设计



![image-20210816114113398](CVPR2021_SMSR.media/image-20210816114113398.png)



![image-20210816114351984](CVPR2021_SMSR.media/image-20210816114351984.png)



**spatial mask 和channel mask 的得到？**

spatial mask 输入特征先输入一个hourglass block， 然后输入gumble softmax 

channel mask 使用 高斯分布随机生成辅助参数然后输入gumble softmax



**为什么使用gumble_softmax？？**

因为其temp 极大时可以得到one-hot分布。其他方法拟合one-hot分布不利于反向传播。



## 损失计算

总的损失
$$
L = L_{SR} + λ*L_{reg}
$$


L_SR为L1 loss。

L_reg为稀疏的正则化损失。$λ$ 权重占比在0.1*1/50  ~ 0.1，定义如下：



![image-20210816115238029](CVPR2021_SMSR.media/image-20210816115238029.png)



![image-20210816115253683](CVPR2021_SMSR.media/image-20210816115253683.png)



网络有K个 sparse mask module 块组成 ，每个sparse mask module 有L 个密集连接的稀疏mask卷积。 
基本可以理解为，所有卷积层的特征输出的激活率。



channel mask 为1 ， 则 spa 是否为1 都可以激活。如果channel mask 不为1, 则spa必须为1才能激活。相比于通道剪枝， 多出了对剪掉的通道的 一些有用空间信息的保留



训练和推导过程不一样，哪里不一样看了代码也不明白。。



## 实验结果

![image-20210816120220229](CVPR2021_SMSR.media/image-20210816120220229.png)![image-20210816120145884](CVPR2021_SMSR.media/image-20210816120145884.png)





文中提到了：**由于内存模式不规则和碎片化，稀疏卷积不能充分利用通用GPU的特性（例如内存合并），需要依靠专门的设计来提高内存局部性和缓存命中率来加速**

也可以看到其在GPU上的表现并不好，时间反而增加。





