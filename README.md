# 深度学习基础 · 14 章课程计划

第一章从感知机、MLP 和卷积实验起步，用 MNIST 对照两种模型，再在 Oxford-IIIT Pet 上编写自己的 CNN。后续章节逐项深入训练与模型设计。

每章先读 handout.pdf，再在 practice.ipynb 中按题号作答。第一章可直接使用，第 2–14 章为后续计划。

| 章 | 主题 | 拟练习的能力 |
|---|---|---|
| [01](ch01/) | 感知机、MLP 与 CNN | 猫照片滤波、MNIST 双模型对照、Oxford-IIIT Pet 二分类 |
| [02](ch02/) | 搭建 CNN 分类器 | 串联卷积、激活、池化与分类头，跟踪每一层的张量维度 |
| [03](ch03/) | 训练一个 CNN | 用 DataLoader、交叉熵和 autograd 写训练循环，先拟合一个小批次 |
| [04](ch04/) | 验证集与错例分析 | 切换训练和评估模式，用混淆矩阵找出易混类别 |
| [05](ch05/) | 优化器与学习率 | 固定初始权重和数据顺序，对照 SGD 与 Adam 的收敛曲线 |
| [06](ch06/) | 过拟合与正则化 | 从训练与验证损失识别过拟合，分别测试增强、权重衰减和 Dropout |
| [07](ch07/) | 归一化与残差连接 | 实现残差块，检查捷径分支尺寸，比较不同深度的训练表现 |
| [08](ch08/) | 迁移学习与微调 | 比较冻结骨干与局部解冻，记录性能和可训练参数量 |
| [09](ch09/) | 编码器与图像分割 | 预测逐像素类别，用掩码叠图和 IoU 定位误差 |
| [10](ch10/) | 序列建模与循环网络 | 整理变长序列批次，检查填充对分类结果的影响 |
| [11](ch11/) | 词向量与注意力 | 由嵌入计算注意力矩阵，验证掩码是否屏蔽填充位置 |
| [12](ch12/) | Transformer 编码器 | 加入位置编码，用同一数据划分与循环网络比较 |
| [13](ch13/) | 保存、恢复与推理 | 核对模型加载前后的预测，恢复优化器状态与训练步数 |
| [14](ch14/) | 综合练习：可复现实验 | 选择一个分类任务，提交基线、单变量实验和失败样例 |

参考资料　[PyTorch 图像分类教程](https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html)

## 编辑与编译

在 Jupyter 中打开章节的 practice.ipynb。编辑 handout.tex 后，在仓库根目录用带中文宏包的 TeX Live 编译。以第 1 章为例：

~~~sh
xelatex -halt-on-error -output-directory=ch01 ch01/handout.tex
~~~

仓库内的文档类来自 [ElegantPaper](https://github.com/ElegantLaTeX/ElegantPaper/tree/40275032d6e3073e658038de30a98e1b4785f052)，随附[原许可证](ElegantPaper-LICENSE.txt)。

## 第一章学生包

从 ch01 打开 [Notebook](ch01/practice.ipynb)，配合[讲稿](ch01/handout.pdf)和[随课论文](ch01/CatsAndDogs.pdf)。先安装匹配的 torch 和 torchvision，再安装 requirements.txt。将教师提供的 data 放到仓库根目录，即可离线读取 MNIST/raw、oxford-pets/{images,annotations} 和 examples/cat.jpg。图像与模型预测保存在本地 data/review。

[Oxford-IIIT Pet 数据来源及署名](https://www.robots.ox.ac.uk/~vgg/data/pets/) · [MNIST 数据格式](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)

### 第一章复核记录

在 PyTorch 2.7.1、torchvision 0.22.1 和 CUDA 环境下，用 Notebook 默认种子、相同的 12,000 个训练样本、2,000 个验证样本和 3 轮训练得到下表。测试集含 10,000 张图。不同硬件和库版本可能产生小幅差异。

| 模型 | 参数量 | 第 3 轮验证准确率 | 测试准确率 |
|---|---:|---:|---:|
| MLP | 101,770 | 93.00% | 93.11% |
| CNN | 20,490 | 96.10% | 96.51% |

运行后可在学生包的 data/review 中找到 filters.png 和 mnist-predictions.png。前者比较同一张猫照片的三种滤波响应，后者标注八张数字图的真值与两种模型的预测。
