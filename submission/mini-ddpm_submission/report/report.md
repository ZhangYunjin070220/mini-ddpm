# 小型 DDPM 在 MNIST 上的训练与加速采样

**从零训练、随机后验跳步与 DDIM 加速采样**

**复现实验（Unconditional DDPM）**

**2026 年 11 月 4 日**

## 摘要

本报告从零实现并训练一个面向 MNIST 的小型 DDPM，包括线性 beta 调度、一步加噪、时间条件 U-Net、MSE 训练和 ancestral sampling。随后在同一检查点上比较 1000/200/50 步随机后验采样，并实现 DDIM 加速路径。实验检验了损失下降、held-out probe、样本多样性和 CPU 耗时，也如实记录了通道错误与小批次欠训练问题。结果表明训练与采样链路有效，但样本仍有明显结构失真，尚不能视为高质量生成模型。

**关键词：** DDPM；MNIST；U-Net；随机后验采样；DDIM

## 1 方法

DDPM 使用 \(T=1000\) 的线性噪声调度：

\[
\beta_t=\beta_{\min}+\frac{t}{T-1}(\beta_{\max}-\beta_{\min}),
\quad \beta_{\min}=10^{-4},\ \beta_{\max}=0.02.
\]

令 \(\alpha_t=1-\beta_t\)、\(\bar\alpha_t=\prod_{s=0}^{t}\alpha_s\)，则一步加噪为

\[
q(x_t\mid x_0)=\mathcal N\left(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)\mathbf I\right),
\quad
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon.
\]

训练时对 batch 随机采样时间步，用 U-Net 预测 \(\epsilon\)，最小化
\(\mathcal L_{\mathrm{MSE}}=\|\epsilon-\hat\epsilon_\theta(x_t,t)\|_2^2\)。
U-Net 使用 128 维正弦时间嵌入、32/64/128 三档通道、两次下采样、残差块、GroupNorm、SiLU、skip connection 和 8×8 最低层 Attention，输出单通道噪声。

标准 1000 步 reverse 过程从纯噪声开始，相邻步使用

\[
\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\hat\epsilon_t}{\sqrt{\bar\alpha_t}},
\]

\[
\mu_t=\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}\hat x_0+
\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t,
\quad
\tilde\beta_t=\frac{\beta_t(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}.
\]

200/50 步实验让当前步 \(t\) 直接跳到 \(s<t\)，使用同一 Markov 链的广义后验：

\[
\beta_{s+1:t}=1-\frac{\bar\alpha_t}{\bar\alpha_s},
\quad
\mu_{s|t}=\frac{\sqrt{\bar\alpha_s}\beta_{s+1:t}}{1-\bar\alpha_t}\hat x_0+
\frac{\sqrt{\bar\alpha_t/\bar\alpha_s}(1-\bar\alpha_s)}{1-\bar\alpha_t}x_t,
\quad
\tilde\beta_{s|t}=\frac{(1-\bar\alpha_s)\beta_{s+1:t}}{1-\bar\alpha_t}.
\]

当 \(s=t-1\) 时与标准 DDPM 后验一致；到达 0 时不再加噪。该方法假设前向链不变且模型估计的 \(x_0\) 足够准确，跳步越多，误差修正机会越少。

## 2 实验设置

MNIST 图像经 ToTensor、均值 0.5/标准差 0.5 归一化到 \([-1,1]\)，再零填充 28×28 到 32×32。正式训练使用全部 60,000 张训练图像，从零训练，不加载预训练权重。

| 项目 | 设置 |
|---|---|
| U-Net 可训练参数 | 1,969,601（严格小于 5,000,000） |
| Epoch / steps | 16 / 30,000 |
| Batch / optimizer | 32 / AdamW，lr \(2\times10^{-4}\)，weight decay \(10^{-4}\) |
| Seed | 2026 |
| 设备 / 耗时 | CPU，16 threads，`num_workers=0`；4,426.95 s（73.78 min） |
| 其他环境 | CUDA 可用（RTX 5060 Laptop），但正式训练未使用 GPU |

## 3 实验结果

训练日志从 step 50 的 loss 0.349143 降至 step 30,000 的 0.019258，最低记录 batch loss 为 0.007913。由于每个 batch 的随机 \(t\) 和噪声不同，曲线存在明显波动，但前期快速下降后在约 0.02–0.04 区间震荡。固定 1,024 张 MNIST test 图像的 probe 中，best/latest 检查点 MSE 分别为 0.017719/0.017069。best 按训练 batch loss 选择，不等于严格验证最优。

![训练损失曲线](../artifacts/formal_cpu_b32_16ep/logs/loss_curve.png)

![Best 检查点 1000 步 8×8 样本](../artifacts/samples/final/formal_best_8x8_steps1000_seed123.png)

最终网格使用 best 检查点和 seed 123。64 张图包含多种可辨认数字，也有笔画断裂、粘连和局部畸变；像素范围为 \([-1,1]\)，最小成对 MSE 为 0.0801，因此不是纯噪声、纯色或重复图。

1000/200/50 步实验共享同一 best 检查点、batch 64、CPU 16 threads、seed 123 和同一初始噪声。以下计时只包含反向采样循环：

| 时间点 | 转移次数 | 采样方法 | 耗时 |
|---:|---:|---|---:|
| 1000 | 999 | 标准 ancestral DDPM | 57.034 s |
| 200 | 199 | 随机广义后验 | 11.521 s |
| 50 | 49 | 随机广义后验 | 2.947 s |

200 步同 seed 重跑逐元素一致，最大绝对差为 0。1000 与 200 步整体质量接近；50 步仍可辨认，但更容易出现粘连、残缺和模糊。另一次单独的 1000 步网格运行记录为 61.395 s，说明 CPU 不同运行之间存在计时波动。

![DDPM 1000/200/50 步样本](step_comparison.png)

## 4 DDIM 补充对比

DDIM 使用 \(\eta=0\) 的确定性更新：

\[
\sigma^2=\eta^2\frac{1-\bar\alpha_s}{1-\bar\alpha_t}
\left(1-\frac{\bar\alpha_t}{\bar\alpha_s}\right),
\quad
x_s=\sqrt{\bar\alpha_s}\hat x_0+
\sqrt{1-\bar\alpha_s-\sigma^2}\hat\epsilon_t+\sigma z.
\]

| DDIM 时间点 | 50 | 20 | 10 |
|---|---:|---:|---:|
| 循环耗时 | 3.664 s | 1.417 s | 0.658 s |

在同一 checkpoint、seed 和初始噪声下，DDIM 20 步重跑最大绝对差为 0。10 步图像仍可辨认，但没有稳定优于 1000 步 DDPM，且部分笔画更粗、粘连更多；DDIM 的主要收益是速度。

![DDPM 与 DDIM 同噪声对比](ddim_step_comparison.png)

## 5 遇到的问题与解决

**下采样通道错误。** 早期 U-Net 的第一次下采样错误地保持 32 通道，而下一残差块期望 64 通道，引起 GroupNorm 权重通道形状不一致。根据错误堆栈将通道映射修正为 32→64→128 后，前向、反向和完整测试恢复正常。

**小批次早期采样接近黑色。** 固定 16 张图的早期实验在 50 步采样时约 99.9% 像素接近黑色。分别测试 50、200、1000 时间点和确定性采样后问题仍存在，说明不只是采样步数导致；同一配置训练延长至 3000 步后，固定 probe loss 从 0.9926 降到 0.0293，样本恢复为可辨认数字。该结果被保留并解释为高噪声区域训练不足。

## 6 局限与结论

- 模型仅约 1.97M 参数、仅使用 MNIST；结果不能直接外推到复杂数据。
- 正式实验在 CPU 上完成，耗时受到线程调度和系统负载影响，不能代表 GPU 性能。
- 评价主要依赖 64 张网格、像素统计和固定 probe；未计算 FID、IS 或分类器准确率。
- 200/50 步依赖跳步后验近似，reduce-step 结果与完整路径不能视为同一分布。
- DDIM 展示了明显速度优势，但本次单 checkpoint、单 seed 对比没有证明明确质量提升。

实验证明训练与采样链路有效：训练损失和 held-out probe 均明显下降，8×8 网格包含多样且可辨认的数字。样本仍有结构失真，因此结论仅支持“小型 DDPM 流程有效”，不支持“达到高质量生成模型”。

**数据来源：** `artifacts/formal_cpu_b32_16ep/logs/`、`artifacts/logs/step_comparison.json`、`artifacts/ddim_comparison/comparison.json` 及对应检查点和图片。
