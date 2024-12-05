

[[_TOC_]]

## REAL-ESRGAN

![image-20210816093833671](./Real_BSRGAN.media/论文展示结果.png)

[paper](./Real_BSRGAN.media/Real-ESRGAN_2107.10833.pdf)

### 论文新意

- 退化过程中常见的**振铃**和**过冲伪像**；------**sinc滤波器**模拟  

- 提出引用高阶退化过程------做两次；

- 采用带有光谱归一化的 **U-Net 鉴别器**；------增强鉴别器能力

- 实现动态合成训练对------ pooling 池结构

  作者表示 **Real-ESRGAN 在去除伪像和恢复纹理细节方面都优于以前的方法。**

**振铃**和**过冲伪像** 我的理解是 模糊,像 像素点左右摇摆留下的虚影

### 退化过程

#### 经典退化模型  

经典退化模型 由**模糊**、**降采样**、**噪声**、**JPEG压缩**组成。

**真实图像 y 首先与模糊核 k 进行卷积。 然后执行具有比例因子 r 的下采样操作,再添加噪声 n ，最后采用JPEG 压缩。**

$`x=D(y)=[(y \circledast k)_\downarrow_r+n]_{JPEG}`$

**压缩图像的质量由质量因子决定，其中因子越小表示压缩率越高，质量越差。**

![image-20210816111217620](./Real_BSRGAN.media/双阶盲道.png)

#### 高阶退化模型

本文作者在 在模糊 过程中加入 **sinc滤波器** 模拟 **振铃**和**过冲伪像**

原句为 We further incorporate sinc filters in the synthesis process to simulate the **common ringing** and **overshoot artifacts**. 

两阶过程模拟退化，每个阶段都采用经典的传统退化模型 模糊、噪声、压缩、resize等 + sinc滤波器来合成共同振铃和过冲伪像。

**伪像** 通常表现为图像中锐利过渡附近的虚假边缘。**振铃 伪像**是边缘过渡处的跳跃增加；

**伪像** 产生原因是 信号在没有高频的情况下是带宽受限的。通常由锐化算法、JPEG压缩产生。

**sinc滤波器**，理想化的滤波器，可截断高频，为训练对合成振铃和过冲伪像。

**sinc滤波器**定义：

$`\boldsymbol{k}(i, j)=\frac{\omega_{c}}{2 \pi \sqrt{i^{2}+j^{2}}} J_{1}\left(\omega_{c} \sqrt{i^{2}+j^{2}}\right)`$

其中(i,j)为核坐标,ωc 是截止频率； $`J_1`$ 是第一阶**贝塞尔**函数,可以很好的合成振铃和过冲伪像

sinc滤波器 放在 模糊过程和合成的最后一步。且在最后一步时,使用sinc过滤器和 JPEG 压缩的顺序随机交换以覆盖更大的退化空间。

##### 部分退化细节

在退化最后一层 将图像resize到÷4倍大小。
高斯核、广义高斯核和高原形核，概率为{0.7,0.15,0.15}
模糊核大小是从 {7, 9, ...21} 中随机选择的。
模糊标准偏差 σ 取自 [0.2, 3]（第二次退化过程为 [0.2, 1.5]）
形状参数 β 分别从 [0.5, 4] 和 [1, 2] 中采样，用于广义高斯核和高原形核。 
使用概率为 0.1 的 sinc 核。 
以 0.2 的概率跳过第二次模糊退化。
高斯噪声、泊松噪声采用概率为{0.5，0.5}，噪声sigma范围随机 
泊松噪声尺寸设置为[1，30]和[0.05,3]，第二次设置为[1，25]和[0.05,2.5]
灰度噪声设置为0.4.
JPEG压缩质量因子设置[30,95]
sinc滤波器的应用概率设置为0.8；

### pool 池结构

以队列的方式存储数据，及时合成数据，让数据尽量不一样。 代码中 最高设置值为 180. 普通电脑达不到，40-50就够了

### 训练

训练分为两个阶段 作用 **更好的收敛**  --------作者认为 直接第二步骤 训练 也是可以的，就是耗时直线上升。

### 生成器(原ESRGAN网络)

![网络模型](./Real_BSRGAN.media/image-20210819175118250.png)

采用与ESRGAN相同的生成器，具有多个残差密集块（RRDB）的深度网络。

使用 pixel-unshuffle 来减少空间尺寸，并扩大通道尺寸。

### 损失函数

第一阶段使用L1损失面向PSNR模型； 

第二阶段生成器使用第一阶段的模型作为初始化模型，结合L1损失、感知损失、GAN损失来训练。

采用**指数移动平均值**<font color=red>EMA</font>获得更稳定的训练和更好的性能 

指数移动平均（Exponential Moving Average）也叫权重移动平均（Weighted Moving Average），是一种给予近期数据更高权重的平均方法。

#### 第一阶段

损失函数 为 L1损失  对比 为 HR图 和 网络output图

#### 第二阶段 

使用L1损失、感知损失、GAN损失。

对比参数为 真实HR经过**USM**的图 和 网络 输出参数

##### 感知损失

​	VGG19中的{conv1-conv5}特征图，权重为{0.1,0.1,1,1,1} 作为感知损失。

##### GAN损失 具有谱归一化的U-net鉴别器  

​	参数 是  真实HR经过**USM（图像锐化）**的图 与 网络output图

​	U-Net输出每个像素的真实度值,可以为生成器提供详细的每个像素反馈.

​	采用 谱归一化 SN 来稳定.

- **谱归一化作用**
  - 稳定 U-net 训练
  - 有利于减轻GAN训练引入的尖锐和伪像

### 消融实验

使用**sinc滤波器**训练的模型可以去除一些伪像。

ESRGAN模型无法还原（转沙，灌木）详细的纹理，甚至在灌木上产生不太舒服的伪像

U-Net 设计可以改善局部细节，但引入了不自然的纹理，增加了训练的不稳定性。

U-Net + SN 谱归一化可以在稳定训练动态的同时改善恢复的纹理。

为了降低训练的不稳定性 作者采用先使用L1 loss 训练一遍网络,

### 缺陷

1、建筑和室内场景，可能有扭曲的线条。锯齿问题

2、GAN训练可能在某些样本上引入令人不快的伪像 

3、还是无法完全拟合现实世界的复杂退化。



## 振铃 ringing

​	图像复原中损失高频信息会产生振铃效应．

​	图像处理中，对一副图像进行滤波处理，选用的频域滤波器具有陡峭的变化，则会产生**振铃**

​	输出图像中的灰度剧烈变化处产生的震荡．通俗解释 就是 模糊,像像素点左右摇摆留下的虚影

​	**sinc 是进行图像滤波的主要因素,两边的余波将对图像产生振铃效应**

​	[详解](https://blog.csdn.net/fengye2two/article/details/79895542)

## 伪像 伪像 artifacts

 **伪像**是由超声波本身的物理特性等多种因素造成的非人体本身的真实图像。

 **伪像** 结果就是  图像会存在拖影

**振铃和伪像 都会让图像产生阴影**



## sinc函数

sinc 函数 ，有时区分为归一化sinc函数和非归一化的sinc函数。都是正弦函数和单调递减函数1/x的乘积。
信号处理领域中　sinc 滤波器: 全部除去给定带宽之上的信号分量，而只保留低频信号的理想电子滤波器。

### 一维sinc函数

归一化sinc函数表达式为$`sinc(x)=\frac{sin(πx)}{πx}`$

非归一化sinc函数表达式为$`sinc(x)=\frac{sin(x)}{x}`$

两种情况下，函数在0点的奇异点有时显式地定义为1，sinc函数处处可解析。非归一化sinc函数等同于归一化sinc函数，只是它的变量中没有放大系数π。

红色为归一化sinc(x)函数图 ,黑色为非归一化sinc(x)函数

![image-20210816101854608](./Real_BSRGAN.media/一维的sinc二维图.png)

### 二维sinc函数

二维的sinc函数是一维sinc函数的拓展，定义为$`sinc(x,y)=\frac{sin(πx)}{πx}×\frac{sin(πy)}{πy}`$

![image-20210816101657317](./Real_BSRGAN.media/二维的sinc，三维透视图.png)

sinc函数与Sa函数的数学表达形式相同，Sa函数称为采样函数，或抽样函数，用Sa(x)表示.

抽样信号是指正弦函数和自变量之比构成的函数，其表达式为$`Sa(t)=\frac{sint}{t}`$，抽样函数是一个偶函数，在t的正负两方向振幅都逐渐衰减，当t=π的整倍数时，函数值等于零。

 

## 图像锐化

### 非锐化掩模USM（Unsharpen Mask）与锐化掩模 SM（Sharpen Mask）

掩膜操作可以提高图像对比度，对比度提高可以增加图像感官度、锐化，让看起来有点模糊的图像更清晰。
原理：提取图像的高频分量，再用一个参数放大之后与原图叠加，这样就产生了一个增强了边缘的图像。

#### 提取图像的高频分量的做法有两种：

- 1.直接使用高通滤波器，得到高频分量。

- 2.通过低通滤波器，再用原图减去低频就得到了高频信息。

#### 锐化掩模 SM 锐化增强算法 -加法操作

效果图 = 源图像+w*高频分量图像；其中w表示权重（0.1～0.9），默认为0.6

矩阵的掩膜操作十分简单，根据掩膜来重新计算每个像素的像素值，掩膜（mask 也被称为Kernel）。直接提取高频的方法有sobel算法、laplcian算子，sobel算子是图像的一阶导数，提取的是梯度信息，分水平和垂直两种，常常用来做边缘检测、方向判别，sobel算子在斜坡处不为0，因此会产生较粗的边缘。laplcian算子是图像的二阶导，在图像开始变化和结束变化的地方值不为0，渐变时结果为0，因此laplacian比sobel算子更适合做sharpen。

<img src="./Real_BSRGAN.media/掩码.png" alt="掩码图" style="zoom:50%;" />

#### 非锐化掩模 USM 锐化增强算法 -减法操作
效果图 = （源图像– w*低频分量图像）/（1-w）；其中w表示权重（0.1～0.9），默认为0.6

除了直接提取高频的方法外，我们也可以先提取低频，原图减去低频得到高频。这种方法称为非锐化掩（unsharpen mask），我们常使用低通滤波器（高斯、双边）对图像进行滤波，这种方法滤波器很好控制（包括大小和强弱），从而可以控制高频分量的强弱。

图像卷积处理实现锐化有一种常用的算法叫做Unsharpen Mask方法，这种锐化的方法就是对原图像先做一个高斯模糊，然后用原来的图像减去一个系数乘以高斯模糊之后的图像，然后再把值Scale到0～255的RGB像素值范围之内。基于USM锐化的方法可以去除一些细小的干扰细节和噪声，比一般直接使用卷积锐化算子得到的图像锐化结果更加真实可信。

### 代码实现

```C++
void quick_opencv::unsharpenMask_Demo(Mat &image)
{
	// 非锐化掩模
	// USM锐化公式：（源图像– w*高斯模糊）/（1 - w）；其中w表示权重（0.1～0.9），默认0.6
	Mat blur_img, usm;
	GaussianBlur(image, blur_img, Size(0, 0), 25);
	addWeighted(image, 1.5, blur_img, -0.5, 0, usm);
	imshow("非锐化掩模", usm);
}

void quick_opencv::sharpenMask_Demo(Mat &image)
{
	//掩膜操作
	int channels = image.channels();//图像的通道数
	int cols = (image.cols)*image.channels();//列数*通道数
	int rows = image.rows;//行数
	Mat dst = Mat::zeros(image.size(), image.type());//初始化 dst
	for (int row = 1; row < rows - 1; row++) 
	{
		const uchar* previous = image.ptr<uchar>(row - 1);//上一行
		const uchar* current = image.ptr<uchar>(row);//当前行
		const uchar* next = image.ptr<uchar>(row + 1);//下一行
		uchar* output = dst.ptr<uchar>(row);
		for (int col = 1 * channels; col < cols - 1 * channels; col++) {
			//掩膜操作：I(i,j) = 5*I(i,j) - [I(i-1,j)+I(i+1,j)+I(i,j-1)+I(i,j+1)]
			output[col] = saturate_cast<uchar>(5 * current[col] - (previous[col] + next[col] + current[col + channels] + current[col + channels]));
		}
	}
	imshow("锐化掩模", dst);
}

```



```python
# ##  锐化掩模
img = cv2.imread("./test.jpg")
def sharp(img):
	dst1 = cv2.GaussianBlur(img, (101, 101), 100) 
	img_enhance = cv2.addWeighted(img, 2, dst1, -1, 0);
	return img_enhance

# ## 非锐化掩膜
def usm_sharp(img, weight=0.5, radius=50, threshold=10):
    if radius % 2 == 0:
        radius += 1
    blur = cv2.GaussianBlur(img, (radius, radius), 0)
    residual = img - blur
    mask = np.abs(residual) * 255 > threshold
    mask = mask.astype('float32')
    soft_mask = cv2.GaussianBlur(mask, (radius, radius), 0)
    K = img + weight * residual
    K = np.clip(K, 0, 1)
    return soft_mask * K + (1 - soft_mask) * img
```

## 指数移动平均值EMA

[详解](https://blog.csdn.net/zhang2010hao/article/details/91599411)



## 谱归一化 SN

​	Spectral Normalization 简写 SN 不破坏矩阵结构 为了使得GAN网络收敛。gan 网络中使用的惯招。 

[详解1](https://zhuanlan.zhihu.com/p/63957812)

[详解2](https://blog.csdn.net/StreamRock/article/details/83590347)

## 代码 总结

代码写的有意思,之前没有遇到过

通过修改总文件里的  参数,使用不同的 数据、网络模型、loss函数、方法、方案、类等 

[来源](https://github.com/facebookresearch/fvcore/blob/master/fvcore/common/registry.py) facebookresearch 里面的 

代码框架示例 :

├── archs
│   ├── __init__.py
│   ├── *\_arch.py
├── data
│   ├── __init__.py
│   ├── *\_dataset.py
├── losses
│   ├── __init__.py
│   ├── losses.py
├── models   
│   ├── __init__.py
│   ├── *\_model.py
├── registry.py

registry.py 代码格式如下：

```python
class Registry():
    def __init__(self, name):
        self._name = name
        self._obj_map = {}

    def _do_register(self, name, obj):
        assert (name not in self._obj_map), (f"An object named '{name}' was already registered "
                                             f"in '{self._name}' registry!")
        self._obj_map[name] = obj
    def register(self, obj=None):
        if obj is None:
            def deco(func_or_class):
                name = func_or_class.__name__
                self._do_register(name, func_or_class)
                return func_or_class
            return deco
        name = obj.__name__
        self._do_register(name, obj)
    def get(self, name):
        ret = self._obj_map.get(name)
        if ret is None:
            raise KeyError(f"No object named '{name}' found in '{self._name}' registry!")
        return ret
    def __contains__(self, name):
        return name in self._obj_map
    def __iter__(self):
        return iter(self._obj_map.items())
    def keys(self):
        return self._obj_map.keys()
**_REGISTRY = Registry('××') # 定义 某个 方案 
#eg: DATA_REGISTRY = Registry('dataset') # 定义 图像制作方式 方案 的参数
#eg: ARCH_REGISTRY = Registry('arch')  # 网络 都是通过参数选取的  在每个参数类前加入 @MODEL_REGISTRY.register() 即可
#eg: MODEL_REGISTRY = Registry('model')  # 传入数据处理 选取网络模型
#eg: METRIC_REGISTRY = Registry('metric') # 测试的方案  PSNR SSIM niqe 等
```

arch 包下其他能导入的包文件 示例如下：

```python
from basicsr.utils.registry import ARCH_REGISTRY
from torch import nn as nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm

@ARCH_REGISTRY.register()
class UNetDiscriminatorSN(nn.Module):
    """Defines a U-Net discriminator with spectral normalization (SN)"""
    def __init__(self, num_in_ch, num_feat=64, skip_connection=True):
        super(UNetDiscriminatorSN, self).__init__()
		×××
    def forward(self, x):
        ×××
        return out
# 比较注意的是  类名 或者方法名 eg： UNetDiscriminatorSN
```

各个包下init 文件格式相似，以 arch 包下 \_\_init\_\_.py文件 为例

```python
import importlib
from copy import deepcopy
from os import path as osp
from registry import ARCH_REGISTRY
__all__ = ['build_network']
arch_folder = osp.dirname(osp.abspath(__file__))
arch_filenames = [osp.splitext(osp.basename(v))[0] for v in scandir(arch_folder) if v.endswith('_arch.py')]
print("arch_filenames",arch_filenames)
_arch_modules = [importlib.import_module(f'basicsr.archs.{file_name}') for file_name in arch_filenames]
def build_network(opt):
    opt = deepcopy(opt)
    network_type = opt.pop('type')
    net = ARCH_REGISTRY.get(network_type)(**opt)
    logger = get_root_logger()
    logger.info(f'Network [{net.__class__.__name__}] is created.')
    return net
```



调用格式如下：

```python
from basicsr.utils.registry import MODEL_REGISTRY
@MODEL_REGISTRY.register()
class SRModel(BaseModel):
    """Base SR model for single image super-resolution."""
    def __init__(self, opt):
        super(SRModel, self).__init__(opt)
        # define network
        self.net_g = build_network(opt['network_g'])  # 此处 build_network  就和 __init__.py 中 build_network 相互对应了
```





