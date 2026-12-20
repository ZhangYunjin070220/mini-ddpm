# 小型类别条件 DDPM 在 MNIST 上的训练与 DDIM 评估

**从项目内无条件模型继续训练条件模型，并用独立分类器评估 10/20/50/200 步采样**

**2026 年 11 月 17 日**

## 摘要

本项目先从头训练一个面向 MNIST 的小型无条件 DDPM，再用该项目的无条件 best 检查点初始化类别条件 U-Net，并继续训练 8 个 epoch。条件模型把 MNIST 标签映射为 64 维类别嵌入，投影到 128 维后与正弦时间嵌入相加，再通过各残差块的逐通道加性调制进入网络。使用固定的独立 MNIST 分类器评估四档 DDIM 采样，每档 10,000 张未筛选图像，10/20/50/200 步的条件准确率分别为 80.04%、79.74%、79.34% 和 78.82%。本 checkpoint 上没有出现“步数越多、条件准确率越高”的单调趋势；增加步数的主要确定代价是采样时间，而条件遵循程度、视觉清晰度和多样性需要用不同证据分别判断。

**关键词：** DDPM；MNIST；类别条件生成；DDIM；独立分类器

## 1 方法

### 1.1 前向加噪、噪声预测与 DDPM 训练

扩散使用 \(T=1000\) 的线性 beta 调度：

\[
\beta_t=\beta_{\min}+\frac{t}{T-1}(\beta_{\max}-\beta_{\min}),
\quad \beta_{\min}=10^{-4},\ \beta_{\max}=0.02.
\]

令 \(\alpha_t=1-\beta_t\)、\(\bar\alpha_t=\prod_{s=0}^{t}\alpha_s\)。代码 `DiffusionSchedule.q_sample` 用 `extract` 把逐时间系数索引为 \([B,1,1,1]\)，构造

\[
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,
\quad \epsilon\sim\mathcal N(0,\mathbf I).
\]

训练函数 `src/train.py::train_step` 接收 MNIST 的 \(x_0\in[B,1,32,32]\) 和标签 \(y\in[B]\)。它随机采样 \(t\in\{0,\ldots,999\}\) 与同形状噪声，得到 \(x_t\) 后调用 `UNet(x_t,t,y)` 预测噪声。优化目标为

\[
\mathcal L_{\mathrm{MSE}}=
\left\|\epsilon-\epsilon_\theta(x_t,t,y)\right\|_2^2,
\]

随后执行 `loss.backward()` 和 `optimizer.step()`。每个 batch 的时间步和各像素噪声不同，因此模型学习的是不同噪声水平、不同条件标签下的去噪方向，而不是只记忆某一个固定加噪结果。

这一训练目标的理解是：给定同一条 MNIST 图像 \(x_0\)、随机时间 \(t\) 和随机噪声 \(\epsilon\) 后，`q_sample` 把真实噪声按 \(\bar\alpha_t\) 混入图像；网络看到的不是原始干净图，而是 \(x_t\)。网络的任务是从 \(x_t\)、时间 \(t\) 和类别 \(y\) 中识别当初加入的噪声方向。随机 \(t\) 使同一权重覆盖从接近原图到接近纯噪声的多个水平，MSE 则让预测误差在训练中直接反向传播。预测 \(\epsilon\) 而不是直接回归 \(x_0\)，是因为 DDPM/DDIM 的反向公式可以直接使用同一个 \(\hat\epsilon_t\) 重建 \(x_0\) 并计算下一步均值。

### 1.2 类别信息进入 U-Net 的真实调用链

条件模型定义在 `src/unet.py::UNet`。当 `num_classes=10` 时，`class_embedding` 是 `nn.Embedding(11,64)`：前 10 个索引对应数字 0-9，索引 10 是学习得到的 null class。对于标签 \(y\in[B]\)，代码中的张量变化为

\[
e_y=\operatorname{Embedding}(y)\in\mathbb R^{B\times64},
\quad u_y=W_c e_y+b_c\in\mathbb R^{B\times128}.
\]

正弦时间嵌入给出 \(e_t\in\mathbb R^{B\times128}\)，`UNet.forward` 先计算 \(h=e_t+u_y\)，再通过两层 `time_mlp` 得到 \(z\in\mathbb R^{B\times128}\)。每个 `ResidualBlock` 的 `time_projection` 为 `SiLU + Linear(128,C)`；其输出从 \([B,C]\) 扩为 \([B,C,1,1]\)，加到该块第一层卷积后的特征图 \([B,C,H,W]\)。因此时间与类别信息实际共享同一条件向量，并进入下采样、最低层和上采样残差块。

需要如实说明：当前实现只包含逐通道加性 bias，也就是

\[
h\leftarrow h+\operatorname{Linear}_{C}(\operatorname{SiLU}(z))[:,:,None,None],
\]

没有实现完整的“scale 与 shift”双分支 FiLM/AdaGN。它仍能让类别改变每个残差块的特征，但不是完整的仿射归一化调制。

训练时 `train_step` 以 `label_dropout=0.1` 随机把 10% 的真实标签替换为 null class，使模型同时见到有标签和无标签样本。null class 在采样时对应不指定数字的路径；dropout 为将来实现 classifier-free guidance 提供训练支持，但本项目的采样代码尚未实现 guidance scale。

### 1.3 DDIM 时间表与更新

`make_sampling_timesteps(N,1000)` 从 999 到 0 均匀取 \(N\) 个时间点，四舍五入并去除重复值，首尾固定为 999 和 0。因此 10/20/50/200 个时间点分别执行 9/19/49/199 次转移。对当前步 \(t\) 和目标步 \(s<t\)，`ddim_transition` 先从模型预测的 \(\hat\epsilon_t\) 恢复

\[
\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\hat\epsilon_t}{\sqrt{\bar\alpha_t}}.
\]

DDIM 的通用方差与更新为

\[
\sigma^2=\eta^2\frac{1-\bar\alpha_s}{1-\bar\alpha_t}
\left(1-\frac{\bar\alpha_t}{\bar\alpha_s}\right),
\quad
x_s=\sqrt{\bar\alpha_s}\hat x_0+
\sqrt{1-\bar\alpha_s-\sigma^2}\hat\epsilon_t+\sigma z.
\]

本实验设置 `eta=0`，所以 \(\sigma=0\)，使用确定性 DDIM：

\[
x_s=\sqrt{\bar\alpha_s}\hat x_0+
\sqrt{1-\bar\alpha_s}\hat\epsilon_t.
\]

对公式的理解是：\(\hat x_0\) 先根据当前噪声图像和网络预测的噪声恢复“网络认为的干净图”，再用目标时间 \(s\) 的 \(\bar\alpha_s\) 把这个估计重新放回对应噪声水平；第二项使用 \(\hat\epsilon_t\) 控制剩余噪声方向。`eta=0` 时没有额外随机项，因此相同初始噪声和模型权重会产生确定性路径；`eta>0` 时再按 \(\sigma\) 注入随机性。减少时间点只减少了网络调用次数，模型仍在完整 1000 个离散时间步上训练，因此少步 DDIM 的误差来自跳步离散化，不能保证步数越少或越多质量就单调变化。

DDIM 可以在训练模型不变的情况下减少实际访问的时间点，但模型仍在原始 1000 步离散调度上训练；跳步越粗，离散化近似越强，且分类器准确率、笔画清晰度和多样性并不保证随步数单调改善。

## 2 实验设置

MNIST 经 `ToTensor`、`Normalize(0.5,0.5)` 映射到 \([-1,1]\)，再将 28×28 零填充为 32×32。正式无条件训练使用全部 60,000 张训练图，从零训练 16 epoch、30,000 步。条件模型由该项目无条件 best 检查点初始化，再使用全部 MNIST 训练 8 epoch、15,000 步；没有加载外部预训练权重。两阶段均使用 AdamW、学习率 \(2\times10^{-4}\)、CPU 16 threads、`num_workers=0`，seed 分别为 2026。

| 项目 | 无条件 DDPM | 类别条件 DDPM |
|---|---:|---:|
| Epoch / optimizer steps | 16 / 30,000 | 8 / 15,000 |
| Batch size | 32 | 32 |
| 可训练参数量 | 1,969,601 | 1,978,625 |
| CPU 训练耗时 | 4,426.95 s | 2,108.22 s |
| 首次 / 最终记录 loss | 0.34914 / 0.019258 | 0.027405 / 0.014477 |
| 最低记录 batch loss | 0.007913 | 0.007779（step 7,100） |

条件模型增加的 9,024 个参数来自 11×64 类别嵌入及 64→128 投影，仍严格小于 5,000,000。用于评估的分类器位于 `src/mnist_classifier.py`，从零训练 20 epoch，共 94,410 个参数，真实 MNIST test 准确率为 **98.25%**、test loss 为 0.05752。分类器输入同样是单通道 32×32、\([-1,1]\)，不使用扩散 U-Net 权重，也不接收 requested label。

![条件训练曲线](../artifacts/conditional_cpu_b32_8ep/logs/loss_curve.png)

## 3 条件 DDIM 结果

四档采样使用同一个条件 best 检查点、seed 321、batch size 128、CPU 16 threads 和 `eta=0`。每组生成 10,000 张图像，标签按 \(0,1,\ldots,9\) 循环排列，每类正好 1,000 张。四组共享完全相同的初始噪声，SHA256 均为 `90c5071a825cb51d044f4eb7a4320fb4fffe352d97f523ec97aaa7e422f821e2`。条件检查点 SHA256 在采样前后均为 `720aae594f1b769170cd0081df65f98527ab38efdd3e7b6b4099b8c5ca420846`。10 步组重跑后逐元素一致，最大绝对差为 0。

| DDIM 时间点 | 转移数 | 正确 / 错误 | 条件准确率 | 平均置信度 | 采样耗时 |
|---:|---:|---:|---:|---:|---:|
| 10 | 9 | 8,004 / 1,996 | **80.04%** | 0.9180 | 105.732 s |
| 20 | 19 | 7,974 / 2,026 | **79.74%** | 0.9210 | 223.839 s |
| 50 | 49 | 7,934 / 2,066 | **79.34%** | 0.9203 | 599.713 s |
| 200 | 199 | 7,882 / 2,118 | **78.82%** | 0.9192 | 2,483.373 s |

四组准确率分母都是全部 10,000 张未筛选样本。分类器只看生成图像，requested label 仅在预测后用于判断是否正确。正确样本平均置信度约为 0.950，错误样本约为 0.790-0.805，说明部分明显失败能够从低置信度观察，但高置信预测仍可能是错误类别。

| 请求类别 | 10 步 | 20 步 | 50 步 | 200 步 |
|---:|---:|---:|---:|---:|
| 0 | 78.1% | 80.1% | 79.8% | 79.8% |
| 1 | 92.1% | 89.5% | 89.0% | 88.6% |
| 2 | 70.4% | 70.1% | 71.6% | 70.7% |
| 3 | 79.3% | 80.0% | 79.1% | 79.5% |
| 4 | 73.1% | 70.7% | 70.0% | 68.5% |
| 5 | 74.7% | 75.0% | 74.1% | 73.6% |
| 6 | 90.3% | 87.6% | 87.6% | 87.1% |
| 7 | 85.2% | 85.8% | 84.2% | 84.1% |
| 8 | 82.2% | 83.0% | 82.1% | 81.1% |
| 9 | 75.0% | 75.6% | 75.9% | 75.2% |

类别 1、6、7 的准确率较高；类别 2、4、5 较低。主要混淆包括 5→3、2→3、3→5、4→9 和 9→7，且这些模式在四档中大体稳定，说明问题主要来自当前条件模型和固定分类器对该模型生成形态的判断，而非某个步数突然产生全新的错误结构。

![DDIM 10 步：前 100 张未筛选样本](../artifacts/conditional_accuracy_eval/samples_original_order_steps_010_10x10.png)
![DDIM 20 步：前 100 张未筛选样本](../artifacts/conditional_accuracy_eval/samples_original_order_steps_020_10x10.png)
![DDIM 50 步：前 100 张未筛选样本](../artifacts/conditional_accuracy_eval/samples_original_order_steps_050_10x10.png)
![DDIM 200 步：前 100 张未筛选样本](../artifacts/conditional_accuracy_eval/samples_original_order_steps_200_10x10.png)

由于四档使用同一初始噪声，样本的整体空间布局高度相关，但类别不清时会表现为断裂、粘连、过粗或错误数字。10 步已有大量可辨认样本，20/50/200 步没有出现稳定、明显的视觉质量跃升；200 步虽然调用模型次数最多，条件准确率反而最低。

![DDIM 10 步混淆矩阵](../artifacts/conditional_accuracy_eval/confusion_matrix_steps_010.png)
![DDIM 20 步混淆矩阵](../artifacts/conditional_accuracy_eval/confusion_matrix_steps_020.png)
![DDIM 50 步混淆矩阵](../artifacts/conditional_accuracy_eval/confusion_matrix_steps_050.png)
![DDIM 200 步混淆矩阵](../artifacts/conditional_accuracy_eval/confusion_matrix_steps_200.png)

![固定规则失败样本](../artifacts/conditional_accuracy_eval/failure_gallery.png)
![同类和跨 seed 多样性面板](../artifacts/conditional_accuracy_eval/diversity_panel.png)

失败画廊每档从所有错误样本中按 confidence 升序、再按 sample index 升序选择前 6 张，没有用成功样本替换。多样性面板使用 50 步、seed 321/322/323 的辅助样本，未计入准确率分母。原始数组中未发现 NaN/Inf、全常数图或逐字节完全重复图；这些像素统计是辅助诊断，不代表 FID 或图像质量分数。

## 4 遇到的问题与解决

**下采样通道错误。** 早期 U-Net 第一次下采样仍保持 32 通道，而下一层残差块期望 64 通道，触发 GroupNorm 权重形状不一致。修正通道映射为 32→64→128 后，前向、反向和测试恢复正常。

**小批次早期样本接近全黑。** 固定 16 张图的早期实验在 50 步采样时约 99.9% 像素接近黑色。排查不同采样步数后问题仍存在；继续训练至 3,000 步后，固定 probe loss 从约 0.993 降至约 0.029，样本恢复为可辨认数字，因此保留为高噪声区域训练不足的诊断案例。

**条件评估标签顺序对齐。** 正式样本使用 `0..9` 循环排列；评估脚本曾按“每类连续 1,000 个”解释数组。修正为 `np.tile(np.arange(10), samples_per_class)` 后，requested labels 与原始样本索引一致，并增加对应测试，避免准确率错位。

## 5 实现归属与参考来源

本项目的可核验实现范围如下：数据加载与 32×32 预处理、线性 beta 调度、`q_sample`、时间/类别嵌入、残差 U-Net、MSE 训练循环、DDPM/随机后验/DDIM 反向采样、条件批量采样、独立 MNIST 分类器和条件准确率统计均由本仓库源码实现。条件模型只是从本项目自己的无条件 best 检查点继续训练，没有加载外部预训练权重；条件采样则复用本仓库 `src/sample.py::ddim_sample`，不是另写一套公式。

代码与算法的参考边界是：网络和采样公式依据 DDPM/DDIM 原论文，PyTorch API 依据官方文档，MNIST 读取与 ToTensor/Normalize 依据 torchvision 官方接口；其余网络组织、训练日志、条件嵌入、分类器与评估脚本根据本项目需求自行编写。仓库中没有记录到直接复制的外部实现、教程代码或公开仓库片段。**TODO（提交前人工确认）：** 若作者曾在仓库外参考示例代码，应人工补充具体链接；本报告不会猜测未记录来源。

| 内容 | 本项目实现或依据 |
|---|---|
| 数据加载、32×32 预处理、前向加噪 | `src/data.py`、`src/diffusion.py`；按 DDPM 前向公式自行实现 |
| U-Net、时间嵌入、类别嵌入、训练循环 | `src/unet.py`、`src/train.py`；残差块、skip connection 和条件注入在本仓库实现 |
| DDPM、随机后验、DDIM 采样和网格 | `src/sample.py`、`src/ddim_comparison.py`；按论文公式自行实现 |
| 条件批量采样 | `src/evaluate_conditional.py`；复用 `src/sample.py` 的 `ddim_sample` |
| 独立分类器和准确率评估 | `src/mnist_classifier.py`、`src/evaluate_conditional_accuracy.py`；从零实现和训练 |
| 算法来源 | Ho 等，DDPM，NeurIPS 2020；Song 等，DDIM，ICLR 2021 |
| 库与官方文档 | PyTorch：`nn.Embedding`、`GroupNorm`、`AdamW`、`inference_mode`；torchvision：MNIST、transforms；matplotlib、numpy、pytest |

## 6 局限与结论

- 模型仅有约 1.98M 参数，只验证 MNIST；分类器准确率 98.25% 也意味着仍有约 1.75% 的真实测试错误率。
- 条件准确率衡量“分类器是否把图像判成请求类别”，不等同于视觉质量；视觉清晰度、多样性和失败现象需要分别报告。
- 四档共享一个 checkpoint、一个主 seed 和同一初始噪声，适合控制变量，但不足以估计 seed 或训练随机性带来的方差。
- DDIM 减少时间点数量，但本 checkpoint 上更多步数没有提高条件准确率。该结论不能外推为 DDIM 普遍无效。
- 本项目没有计算 FID、IS 或人工评分，不能声称达到这些指标对应的质量水平。

总体而言，类别标签确实进入了网络并明显控制生成类别，四档 DDIM 都能产生可辨认样本；但约 20% 的条件错误和明显的结构失真表明，该模型适合作为课程项目中的条件生成流程验证，不应被描述为高质量生成模型。

**数据来源：** `experiments/` 中的条件采样/评估 JSON、`artifacts/conditional_accuracy_eval/` 的汇总 JSON、CSV、四档 `.npz` 和本文引用 PNG。

## 参考文献

[1] J. Ho, A. Jain, and P. Abbeel, “Denoising Diffusion Probabilistic Models,” NeurIPS 2020, arXiv:2006.11239；[2] J. Song, C. Meng, and S. Ermon, “Denoising Diffusion Implicit Models,” ICLR 2021, arXiv:2010.02502；[3] PyTorch Documentation, https://docs.pytorch.org/docs/stable/；[4] Torchvision Documentation, https://docs.pytorch.org/vision/stable/.
