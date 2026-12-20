# mini-ddpm

Browser-based DDPM digit generation with WebGPU

在 MNIST 上从零训练一个小型 DDPM，并比较同一检查点的不同反向采样步数。

## 项目目标

- 实现线性 beta 调度和 $q(x_t \mid x_0)$ 一步加噪。
- 训练一个小型 U-Net 预测噪声，并以 MSE 作为训练目标。
- 实现反向扩散采样。
- 使用同一个检查点比较 1000、200、50 步采样，输出 8x8 样本网格并记录耗时。
- 提交可运行代码、所需配置/记录和突出条件生成评估的 3-5 页实验报告。

## 目录结构

```text
mini-ddpm/
|-- src/
|   |-- data.py                  # MNIST 数据加载与 32x32 预处理
|   |-- diffusion.py             # 线性 beta 调度与前向加噪
|   |-- train.py                 # DDPM 训练、日志与可恢复检查点
|   |-- unet.py                  # 时间/类别条件小型 U-Net 与参数检查
|   |-- sample.py                # DDPM、随机后验和 DDIM 采样
|   |-- evaluate_conditional.py  # 均衡条件 DDIM 大批量采样
|   |-- mnist_classifier.py      # 独立 MNIST 分类器与条件评估 API
|   |-- evaluate_conditional_accuracy.py
|   `-- visualize_forward.py     # 前向加噪可视化
|-- tests/                       # 数据、模型、训练、采样和评估测试
|-- artifacts/
|   |-- data/                    # 自动下载的 MNIST（默认被 Git 忽略）
|   |-- checkpoints/             # 检查点（默认被 Git 忽略）
|   |-- samples/                 # 中间样本（默认被 Git 忽略）
|   |   `-- final/               # 最终对比图与耗时记录（允许提交）
|   |-- logs/                    # 日志（默认被 Git 忽略）
|   `-- debug/                   # smoke test 与纯调试产物
|-- report/                      # 最终实验报告
|-- experiments/                 # 可复现的校准与实验摘要
|-- AGENTS.md                    # 本项目工程约束
|-- requirements.txt
`-- README.md
```

## 环境与预期命令

项目使用 Python 3.11。当前已在项目隔离目录 `.python311/` 安装 Python 3.11.9，并创建 `.venv` 虚拟环境；系统默认的 Python 3.14.7 未用于本项目。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
pytest -q
```

下载 MNIST 并生成前向加噪可视化：

```powershell
python -m src.visualize_forward --data-dir artifacts/data --output artifacts/samples/forward_process.png
```

检查 U-Net 可训练参数量，并记录一次 CPU 单批次前向/反向耗时：

```powershell
python -m src.unet --check
python -m src.unet --benchmark --batch-size 16
```

运行训练；`--data-limit` 可用于小样本调试，`--resume` 接收检查点路径：

```powershell
python -m src.train --epochs 10 --batch-size 64 --learning-rate 0.0002 --seed 42
python -m src.train --epochs 10 --batch-size 16 --data-limit 32 --checkpoint-every 1 --log-every 1 --save-dir artifacts
python -m src.train --epochs 12 --data-limit 32 --resume artifacts/checkpoints/latest.pt
```

标准 1000 步采样入口：

```powershell
python -m src.sample --checkpoint artifacts/checkpoints/latest.pt --steps 1000 --grid 8 --seed 123 --output artifacts/samples/ddpm_samples.png
```

单批过拟合诊断使用固定样本训练，并从中间检查点生成诊断图，不代表正式模型质量：

```powershell
python -m src.overfit_diagnostic --steps 1000 --batch-size 16 --learning-rate 0.0002 --seed 2026 --device cpu
```

### CPU 短训练校准

2026-11-03 使用真实 MNIST 的 10,000 张固定随机子集、8 epoch、batch 32 完成了 2,504 步校准，耗时 420.28 秒。固定 seed 预览从早期稀疏轮廓逐渐出现可辨认数字；固定 1,024 张 MNIST test 子集的 validation MSE 从 step 250 的 0.04313 降至 step 2504 的 0.02320，未观察到验证损失回升。完整记录见 [calibration_summary.json](experiments/calibration_summary.json)。

校准选择 batch 32：同一 10,000 张、1 epoch 下，batch 32 与 batch 64 分别耗时约 47.9 和 49.8 秒，但 batch 32 执行 313 次更新，batch 64 执行 157 次。记录的进程工作集约为 0.94 GB 和 1.13 GB，未出现内存压力。

选定正式训练配置为完整 MNIST、16 epoch、batch 32、AdamW 学习率 0.0002、seed 2026、CPU、`num_workers=0`。按校准端到端吞吐估算约 1.40 小时，规划时预留到约 1.7 小时：

```powershell
python -m src.train --epochs 16 --batch-size 32 --learning-rate 0.0002 --seed 2026 --save-dir artifacts/formal_cpu_b32_16ep --checkpoint-every 500 --log-every 50 --preview-every 1000 --preview-grid 4 --preview-steps 50 --preview-seed 123 --num-workers 0 --device cpu
```

该配置随后已用于正式训练，实际结果见下文“正式 CPU 训练结果”。

### 正式 CPU 训练结果

2026-11-03 已按上述配置完成完整 MNIST 训练：60,000 张图像、16 epoch、30,000 个优化步，使用 CPU、batch 32、AdamW 学习率 0.0002 和 seed 2026。实际训练耗时 4426.95 秒，约 73.78 分钟。模型可训练参数为 1,969,601。

记录的第一个日志 loss 为 0.34914，最终日志 loss 为 0.019258；最低记录 batch loss 为 0.007913，出现在 step 21,700。固定 1,024 张 MNIST test 图像的 held-out probe 中，best 检查点 MSE 为 0.017719，latest 检查点为 0.017069。

完整配置、Git 状态和版本信息保存在 `artifacts/formal_cpu_b32_16ep/logs/train_config.json`。训练结束后使用 best 检查点生成标准 1000 步 8×8 网格：

```powershell
python -m src.sample --checkpoint artifacts/formal_cpu_b32_16ep/checkpoints/best.pt --steps 1000 --grid 8 --seed 123 --output artifacts/samples/final/formal_best_8x8_steps1000_seed123.png --device cpu --label "FORMAL CPU TRAINING | BEST CHECKPOINT"
```

正式实验记录见 [formal_cpu_b32_16ep.json](experiments/formal_cpu_b32_16ep.json)。该模型已具备进行 1000/200/50 步对比的条件，但生成结果仍有可见的笔画断裂、粘连和形态失真，不能据此承诺最终图像质量。

### 采样步数对比

使用同一个 best 检查点（step 21,700），batch size 64、CPU 16 线程、seed 123。三种方法的初始噪声张量完全相同。1000 步使用标准 ancestral sampling；200 和 50 步使用随机广义 posterior sampling。

| 时间点数量 | 实际转移次数 | 反向循环耗时 |
|---:|---:|---:|
| 1000 | 999 | 57.034 s |
| 200 | 199 | 11.521 s |
| 50 | 49 | 2.947 s |

200 步使用相同初始噪声重新执行后，输出逐元素完全一致，最大绝对差为 0。结果图保存在 `artifacts/samples/sample_steps_{1000,200,50}.png`，完整记录见 `artifacts/logs/step_comparison.json`，合并图见 [step_comparison.png](report/step_comparison.png)。

图像观察显示，三种设置均保留可辨认的数字形态和多样性。1000 与 200 步整体接近，没有稳定的质量下降趋势；50 步仍能生成数字，但可见更多的笔画粘连、变形和局部模糊。像素范围均为 `[-1,1]`，64 张图的最小成对 MSE 均大于 0.079，未发现重复图。以上是视觉和基础像素统计判断，没有计算 FID 或其他未实现的生成指标。

广义 posterior 方法假设原始线性 beta 前向 Markov 链不变，并用模型估计的 \(x_0\) 构造跳步条件后验。其主要的局限是跳步方差依赖 epsilon 预测质量；当时间点减少时，模型误差会通过更少的修正机会累积，因此更少步数不保证与完整 ancestral 路径具有相同的样本分布。

### DDIM 加速采样

DDIM 使用与 DDPM 相同的训练模型和 `alpha_bar`，但将反向更新改写为可由 epsilon 直接确定的方向。对目标步 \(s<t\)，定义

\[
\sigma^2=
\eta^2\frac{1-\bar\alpha_s}{1-\bar\alpha_t}
\left(1-\frac{\bar\alpha_t}{\bar\alpha_s}\right),
\]

\[
x_s=\sqrt{\bar\alpha_s}\hat x_0+
\sqrt{1-\bar\alpha_s-\sigma^2}\hat\epsilon_t+
\sigma z.
\]

其中 \(z\sim\mathcal N(0,I)\)。`eta=0` 时 `sigma=0`，形成确定性 DDIM；`eta>0` 时加入随机项，并在目标 step 0 不再添加噪声。当前实现只接受 `eta in [0,1]`。

命令行示例：

```powershell
python -m src.sample --checkpoint artifacts/formal_cpu_b32_16ep/checkpoints/best.pt --method ddim --eta 0 --steps 20 --grid 8 --seed 123 --output artifacts/ddim_comparison/ddim_20_cli.png --device cpu
```

完整对比脚本：

```powershell
python -m src.ddim_comparison
```

新增对比使用相同 best 检查点、seed 和初始噪声。实际反向循环耗时如下：

| 方法 | 时间点数量 | 实际转移次数 | 耗时 |
|---|---:|---:|---:|
| DDPM ancestral | 1000 | 999 | 71.412 s |
| DDPM 随机 posterior | 200 | 199 | 15.058 s |
| DDPM 随机 posterior | 50 | 49 | 3.724 s |
| DDIM eta=0 | 50 | 49 | 3.664 s |
| DDIM eta=0 | 20 | 19 | 1.417 s |
| DDIM eta=0 | 10 | 9 | 0.658 s |

DDIM 20 步重跑后输出逐元素完全一致，最大绝对差为 0。视觉上 DDIM 10/20/50 均保留了可辨认数字，10 步仍有竞争力，但没有相对 DDPM 1000 步的明确质量提升；部分 10 步样本出现笔画过粗、粘连或形态失真。完整图像见 [ddim_step_comparison.png](report/ddim_step_comparison.png)，记录见 [comparison.json](artifacts/ddim_comparison/comparison.json) 和 [ddim_comparison.json](experiments/ddim_comparison.json)。

### 类别条件生成（加分项）

类别条件模型作为独立配置实现，不替换原无条件 U-Net。条件模式使用 10 类 embedding、额外的 null class（索引 10）和 label dropout。类别向量先投影到 128 维，再与正弦时间嵌入相加，随后注入所有残差块。默认 `num_classes=0` 时模型参数和结构与原无条件模型一致。

条件模型从无条件 best 检查点的公共权重初始化，随后在完整 MNIST 上训练 8 epoch：

```powershell
python -m src.train --epochs 8 --batch-size 32 --learning-rate 0.0002 --seed 2026 --save-dir artifacts/conditional_cpu_b32_8ep --checkpoint-every 500 --log-every 50 --preview-every 1000 --preview-grid 4 --preview-steps 50 --preview-seed 123 --conditional --class-embedding-dim 64 --label-dropout 0.1 --init-from artifacts/formal_cpu_b32_16ep/checkpoints/best.pt --num-workers 0 --device cpu
```

训练耗时 35.14 分钟，共 15,000 步。条件模型参数量为 1,978,625，比无条件模型增加 9,024，仍严格低于 5M。最佳记录 batch loss 为 0.007779，最终记录 loss 为 0.014477。

从条件 best 检查点生成按类别分组的样本：

```powershell
python -m src.conditional_samples
```

每类 8 张的 50 步 DDIM eta=0 条件网格见 [conditional_samples_by_class.png](artifacts/conditional_cpu_b32_8ep/conditional_samples_by_class.png)，同初始噪声的 null-class 无条件对照和并排图见 [conditional_vs_unconditional.png](report/conditional_vs_unconditional.png)。这一小网格的早期目视观察是类别 0、1、3、4、6、7、8、9 大多正确对应，类别 2 和 5 有少量错配或变形；后续已用独立分类器在每档 10,000 张未筛选样本上完成定量评估，结果见下文。没有计算 FID。

CLI 也支持指定标签。例如：

```powershell
python -m src.sample --checkpoint artifacts/conditional_cpu_b32_8ep/checkpoints/best.pt --method ddim --eta 0 --steps 50 --grid 8 --seed 123 --class-labels 0 1 2 3 4 5 6 7 8 9 --output artifacts/conditional_cpu_b32_8ep/ddim_conditional_example.png --device cpu
```

label dropout 已启用，为后续 classifier-free guidance 准备；本轮没有实现 guidance scale。完整记录见 [conditional_generation.json](experiments/conditional_generation.json)。旧无条件检查点仍可通过默认路径严格加载，已做实际采样 smoke test。

### 独立 MNIST 分类器

用于后续条件生成评估的分类器位于 `src/mnist_classifier.py`，从零训练，不加载预训练权重，也不复用扩散 U-Net 权重。分类器输入与扩散模型输出完全一致：单通道 32×32、`[-1,1]`。

训练命令：

```powershell
python -m src.mnist_classifier --epochs 20 --batch-size 128 --learning-rate 0.001 --seed 2026 --device cpu --data-dir artifacts/data --output-dir artifacts/classifier_mnist_20ep
```

分类器采用 3 层卷积、GroupNorm、ReLU、两次池化、全局平均池化和线性 10 类输出，共 **94,410** 个可训练参数。真实 MNIST test 最终准确率为 **98.25%**，test loss 为 0.05752；首次 5 epoch 结果 95.53% 单独保留在 `artifacts/classifier_mnist_5ep_baseline/`。

检查点：[mnist_classifier.pt](artifacts/classifier_mnist_20ep/mnist_classifier.pt)  
权重 SHA256：`4953ed1cfaf406eb0e54d772838d3435900c96f01bff5e20edbff0dd9ef4549d`  
检查点文件 SHA256：`7dc79739a8bfdde066be8a563946cc66002432ebced5babefea3ba4d4b062cb9`

固定哈希旁车文件：

- `artifacts/classifier_mnist_20ep/final_weights.sha256`
- `artifacts/classifier_mnist_20ep/checkpoint_file.sha256`

训练曲线和混淆矩阵：

- [training_curve.png](artifacts/classifier_mnist_20ep/training_curve.png)
- [test_confusion_matrix.png](artifacts/classifier_mnist_20ep/test_confusion_matrix.png)
- [test_confusion_matrix.csv](artifacts/classifier_mnist_20ep/test_confusion_matrix.csv)

推理 API `classify_images(model, images)` 只接收图像，返回 logits、10 类 softmax 概率、预测标签和最大置信度，并使用 `eval()` 与 `torch.inference_mode()`。目标标签只会在后续的 `assess_conditional_samples()` 中用于计算准确率，不进入分类器。

完整分类器记录见 [classifier_mnist.json](experiments/classifier_mnist.json)。当前分类器可用于条件生成的相对评估，但仍需同时报告其 1.75% 的真实 test 错误率；类别 4 的准确率约 95.21%，是相对薄弱类别。

### 大批量条件采样入口

`src/evaluate_conditional.py` 复用 `src/sample.py` 的 `ddim_sample`、`load_model_checkpoint` 和 `make_sampling_timesteps`，不复制 DDIM 核心公式。标签按 `0..9` 循环重复，保证每类数量完全相等。

smoke test 命令：

```powershell
python -m src.evaluate_conditional --conditional-checkpoint artifacts/conditional_cpu_b32_8ep/checkpoints/best.pt --samples-per-class 2 --batch-size 20 --steps 10 --eta 0 --seed 321 --device cpu --cpu-threads 16 --output-dir artifacts/debug/conditional_eval_smoke
```

正式四档采样命令：

```powershell
python -m src.evaluate_conditional --conditional-checkpoint artifacts/conditional_cpu_b32_8ep/checkpoints/best.pt --samples-per-class 1000 --batch-size 128 --steps 10 20 50 200 --eta 0 --seed 321 --device cpu --cpu-threads 16 --output-dir artifacts/conditional_eval_1000_per_class
```

入口会一次加载条件模型，在同一 seed 下创建一份全量初始噪声，并在 10/20/50/200 步之间复用同一模型、标签顺序、batch size、CPU 线程和 eta。全部样本按原始顺序保存为压缩 `.npz`；前两个维度之外保留 requested labels、sample order、seed、steps、eta 和预处理说明。只从第一个 batch 生成未筛选网格，不按分类结果挑选。

smoke test 生成 20 张样本，10 步 DDIM 循环耗时 0.239397 秒。检查点文件 SHA256 和模型权重 SHA256 在采样前后均保持不变。完整记录见 [conditional_sampling_smoke.json](experiments/conditional_sampling_smoke.json)。

按 smoke 的单样本单转移耗时线性外推，每类 1000 张的四档采样预计约 61.2 分钟；考虑 batch 增大和 CPU 波动，规划可预留 65–75 分钟。这只是采样估计，不包含后续分类器评估。

正式公平对比也已执行，使用每类 1,000 张、总计每档 10,000 张。实际反向循环耗时：

| DDIM 时间点 | Transition 数 | 采样耗时 |
|---:|---:|---:|
| 10 | 9 | 105.732 s |
| 20 | 19 | 223.839 s |
| 50 | 49 | 599.713 s |
| 200 | 199 | 2,483.373 s |

四档合计 3,412.657 秒，约 56.88 分钟，完整实验墙钟时间约 57.10 分钟。四组始终使用同一条件检查点、seed 321、batch 128、CPU 16 threads、eta=0 和初始噪声。检查点 SHA256 与模型权重 SHA256 在采样前后均完全不变。

正式记录见 [conditional_ddim_1000_per_class.json](experiments/conditional_ddim_1000_per_class.json)。每组均保存 10,000 张未筛选 float32 样本、requested labels、原始顺序、seed、时间表首尾和公共环境信息。10 步组重复运行后逐元素完全一致，最大绝对差为 0。四组均无 NaN/Inf、无全常数图、每类恰好 1,000 张，且组内无逐字节完全重复的样本。

四档原始 NPZ 随后已由固定独立分类器完成评估；分母包含各自全部 10,000 张图像，没有按预测结果筛选。

### 条件 DDIM 准确率评估

使用固定分类器 `artifacts/classifier_mnist_20ep/mnist_classifier.pt` 评估四组全部 10,000 张样本。分类器只读取图像；requested labels 仅在预测完成后用于计算正确性。分母没有经过任何筛选。

| DDIM 步数 | 全量样本 | 条件准确率 | 平均置信度 | 正确样本置信度 | 错误样本置信度 | 采样耗时 | 分类耗时 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 10,000 | 80.04% | 0.9180 | 0.9500 | 0.7896 | 105.732 s | 1.906 s |
| 20 | 10,000 | 79.74% | 0.9210 | 0.9519 | 0.7991 | 223.839 s | 1.891 s |
| 50 | 10,000 | 79.34% | 0.9203 | 0.9507 | 0.8033 | 599.713 s | 1.918 s |
| 200 | 10,000 | 78.82% | 0.9192 | 0.9498 | 0.8052 | 2,483.373 s | 1.851 s |

本分类器的真实 MNIST test 准确率为 98.25%。生成条件准确率约为 79–80%，明显较低，但考虑到未筛选图像中的明显结构失真，这一结果是合理的。10 步在本 checkpoint 上准确率最高，200 步反而最低，说明更多 DDIM 步数没有改善该条件模型的实际类别遵循程度。

图中产物：

- [accuracy_vs_steps.png](artifacts/conditional_accuracy_eval/accuracy_vs_steps.png)
- [inference_time_vs_steps.png](artifacts/conditional_accuracy_eval/inference_time_vs_steps.png)
- [accuracy_time_summary.png](artifacts/conditional_accuracy_eval/accuracy_time_summary.png)
- 四张逐样本预测 CSV、四张混淆矩阵和四张原始顺序 10×10 网格均在 `artifacts/conditional_accuracy_eval/`。
- [failure_gallery.png](artifacts/conditional_accuracy_eval/failure_gallery.png) 按每步最低置信度的 6 个错误样本固定选择。
- [diversity_panel.png](artifacts/conditional_accuracy_eval/diversity_panel.png) 展示 50 步下 seed 321/322/323 的同类样本，不参与准确率统计。

最常见混淆包括 5→3、2→3、3→5、4→9 和 9→7。各类中，2、4、5 的条件准确率最低；1、6、7 相对较高。完整记录见 [conditional_accuracy_eval.json](experiments/conditional_accuracy_eval.json)。

主要文件：

- [conditional_accuracy_summary.json](artifacts/conditional_accuracy_eval/conditional_accuracy_summary.json)
- [predictions_all_steps.csv](artifacts/conditional_accuracy_eval/predictions_all_steps.csv)
- [accuracy_time_summary.csv](artifacts/conditional_accuracy_eval/accuracy_time_summary.csv)
- `predictions_steps_010.csv`、`predictions_steps_020.csv`、`predictions_steps_050.csv`、`predictions_steps_200.csv`
- `samples_original_order_steps_{010,020,050,200}_10x10.png`
- `confusion_matrix_steps_{010,020,050,200}.png`
- [failure_gallery.png](artifacts/conditional_accuracy_eval/failure_gallery.png)
- [diversity_panel.png](artifacts/conditional_accuracy_eval/diversity_panel.png)

### 最终报告

报告源码和 PDF：

- [report.md](report/report.md)
- [report.pdf](report/report.pdf)

报告强调条件嵌入调用链、噪声预测训练、DDIM 公式、四档公平采样的真实耗时、独立分类器准确率、混淆矩阵、失败样本、实现归属和局限。PDF 由 `report/build_report_pdf.py` 从 Markdown 生成。

重新生成 PDF：

```powershell
python report/build_report_pdf.py
```

### 浏览器模型的离线 ONNX 导出

浏览器推理所需的 U-Net 前向模型由离线脚本导出。导出命令：

```powershell
python -m tools.export_web_models
```

输出位于 `web/public/models/`：

- `unconditional.onnx`：`x_t [1,1,32,32] float32`、`timestep [1] int64` → `predicted_noise [1,1,32,32] float32`
- `conditional.onnx`：增加 `class_label [1] int64`，公共范围为 0–9
- `model_metadata.json`：记录 checkpoint/ONNX SHA256、opset、输入输出契约、参数数量、环境、重复导出确定性和 PyTorch/ONNX Runtime CPU 误差

导出使用 opset 17 和 ONNX Runtime basic 常量折叠；最终图中 GroupNorm 表现为 `InstanceNormalization`，没有 `GroupNormalization` 或外部权重文件。导出脚本会各导出两次比较哈希，并对无条件 3 组、条件 9 组固定输入做 CPU 数值验证。

### 跨语言固定对齐数据

PyTorch 和 JavaScript 的随机数生成器不会仅凭同一个 seed 就产生相同高斯张量。跨语言测试统一读取二进制初始噪声，不尝试从 seed 重算。生成命令：

```powershell
python -m tools.build_web_alignment_fixture
```

输出包括：

- `web/public/models/schedule.json`：`T=1000`、beta 起止值、FP32 `alpha_bar`、10/20/50/200 时间点序列及 transition 数说明
- `web/public/fixtures/alignment_initial_noise.bin`：两种模型共享的 `[1,1,32,32]` little-endian C-order float32 初始噪声
- `web/public/fixtures/unconditional_alignment.bin`：无条件模型 t=999 单步预测及 10/20/50/200 步 DDIM 最终张量
- `web/public/fixtures/conditional_label7_alignment.bin`：条件模型 label=7 的同类参考张量
- `web/public/fixtures/manifest.json`：各文件的 shape、dtype、字节序、offset、长度、SHA256、模型绑定、时间表和生成校验

fixture 生成后会重新读取二进制，验证字节级往返与 SHA256。网页验证时直接读取这些文件即可，不需要运行 Python 重新生成。

### 浏览器端 WebGPU 应用

`web/` 下提供 Vite + 原生 JavaScript 应用。`package-lock.json` 固定
`onnxruntime-web@1.31.1` 和 `vite@8.4.4`；WebGPU 入口使用
`onnxruntime-web/webgpu`，并只请求 `webgpu` execution provider。ORT Web 1.31.1 的
WebGPU 启动资源由 `scripts/copy-ort-assets.mjs` 从同版本 npm 包复制到
`web/public/ort/`，不依赖运行时 CDN。

```powershell
Set-Location web
npm ci
npm run dev
npm test
npm run build
npm run check:pages
npm run preview
```

`npm run dev` 使用开发服务器根路径；生产构建默认以 `/mini-ddpm/` 为 base，
对应 `https://<用户名>.github.io/mini-ddpm/`。如果仓库名不同，可在构建时通过
`VITE_BASE` 覆盖。

当前页面支持无条件/条件模式、条件数字 0–9、DDIM 时间点 10/20/50/200、固定
seed、普通 JS PRNG 初始噪声与固定对齐 fixture 两种模式。页面显示 WebGPU 能力、
模型缓存阶段（尚未加载、下载、WebGPU 初始化、已加载）、transition 进度、
first-run/warm-run 分离计时、Canvas 独立绘制耗时和 provider 证据。

真实 Chrome/WebGPU smoke test 已在本机 NVIDIA Blackwell adapter 上完成，并通过
`/mini-ddpm/` 子路径静态资源加载、键盘导航和无 `navigator.gpu` 错误分支检查。
ONNX Runtime 会把 `Reshape` 等 shape/metadata 节点交给 CPU 辅助，页面会明确显示
这一点；U-Net 主体计算和 session 均由 WebGPU execution provider 执行。

本机 headless Chrome + WebGPU 的一次实测记录（仅代表该机器和该次运行）：

- 无条件模型首次加载：约 1.95 s；10 时间点首轮生成：约 775.5 ms；缓存复用后的热轮：约 93.0 ms。
- 条件模型首次加载：约 0.36 s；label=7、10 时间点、固定 fixture 输入的生成：约 170.8 ms；与 Python 最终张量最大绝对差约 `6.91e-6`。
- Canvas 绘制单独计时约 0.3–0.8 ms。
- 空白浏览器上下文屏蔽 `navigator.gpu` 后，页面显示 `navigator-gpu-unavailable` 的具体提示并禁用生成按钮。

实际截图和机器可读记录位于 `artifacts/debug/web_ui/`。

### GitHub Pages 部署配置（尚未推送）

部署目标是 GitHub Project Pages：

```text
https://<用户名>.github.io/mini-ddpm/
```

仓库名建议固定为 `mini-ddpm`。Vite 的生产 base 为 `/mini-ddpm/`；页面代码统一
从 `import.meta.env.BASE_URL` 构造模型、WASM、schedule 和 fixture 的地址。
`web/public/.nojekyll` 会在构建时复制到 `web/dist/.nojekyll`。

ONNX 权重作为普通二进制文件提交和发布，不使用 Git LFS：

- `web/public/models/unconditional.onnx`：7,948,186 字节
- `web/public/models/conditional.onnx`：7,984,916 字节

当前本地构建产物在 `web/dist/`，共 14 个文件、42.89 MiB；最大单文件是
`ort-wasm-simd-threaded.asyncify.wasm`，27.42 MiB。它们低于 GitHub 单文件
100 MiB 的限制，也远低于 GitHub Pages 成品站点 1 GiB 的限制。`web/dist/`
不提交到 Git，由 Actions 每次构建。

官方 Actions 工作流位于 `.github/workflows/deploy-pages.yml`：

- 触发分支：`main`、`master` 的 push，以及手动 `workflow_dispatch`
- 权限：`contents: read`、`pages: write`、`id-token: write`
- 流程：`npm ci` → `npm test` → `npm run build` → `npm run check:pages`
  → `actions/configure-pages@v5` → `actions/upload-pages-artifact@v3`
  → `actions/deploy-pages@v4`
- Pages Source 必须选择 **GitHub Actions**，不要选择 “Deploy from a branch”

本地生产构建与验证命令：

```powershell
Set-Location web
npm ci
npm test
npm run build
npm run check:pages

Set-Location ..
node tools/verify_pages_site.mjs
```

`tools/verify_pages_site.mjs` 会在 `127.0.0.1` 启动静态服务器，将 `web/dist/`
挂载到 `/mini-ddpm/`，再用真实 Chrome/WebGPU 检查 index、JS、CSS、两个 ONNX、
ORT JS/WASM、schedule 和 fixture 的请求、状态码、MIME 和同源依赖。验证记录写入
`artifacts/debug/pages_deploy/static_site_verification.json`。

安全发布顺序如下；本轮不自动配置远端或推送：

1. 先确认 GitHub 用户名、仓库名是否为 `mini-ddpm`、仓库可见性，以及是否授权 push。
2. 运行 `git remote -v`、`git status`，确认没有覆盖或删除用户文件，并确认远端正确。
3. 只暂存已审阅的源码、配置、报告和 `web/public/`，不要用 `git add .` 把本地
   大型实验输出误加入提交；不要提交 `web/node_modules/`、`web/dist/` 或数据/检查点。
4. 提交前展示 `git diff --cached --stat`、`git diff --cached --name-status` 和 commit
   信息。建议 commit 信息：`chore: prepare mini-ddpm GitHub Pages deployment`。
5. 使用 `git push -u origin master`（或远程采用的 `main`）正常推送；不得使用
   `--force`，不得在命令、日志或截图中打印 GitHub token。
6. 推送后在仓库 `Settings → Pages` 确认 Source 为 **GitHub Actions**，等待
   `Deploy GitHub Pages` 工作流完成，再打开目标 URL 验证。

### 任意间隔随机后验采样

对时间表 \(999=t_0>\cdots>t_N=0\)，令当前步为 \(t\)、目标步为 \(s<t\)。同一前向 Markov 链直接跳步的条件后验为

\[
\beta_{s+1:t}=1-\frac{\bar\alpha_t}{\bar\alpha_s},
\]

\[
\mu_{s|t}(x_t,x_0)=
\frac{\sqrt{\bar\alpha_s}\beta_{s+1:t}}{1-\bar\alpha_t}x_0+
\frac{\sqrt{\bar\alpha_t/\bar\alpha_s}(1-\bar\alpha_s)}
{1-\bar\alpha_t}x_t,
\]

\[
\tilde\beta_{s|t}=
\frac{(1-\bar\alpha_s)\beta_{s+1:t}}{1-\bar\alpha_t}.
\]

该推广假设前向过程仍是原来的线性 beta Markov 链，模型预测的 epsilon 能给出 \(x_0\) 的估计，并且跳步后验用上述累计衰减构造方差。不能沿用单步 \(\beta_t\)。当 \(s=t-1\) 时，该式严格退化为标准 DDPM posterior；到达 \(s=0\) 时只使用后验均值，不再添加噪声。

`num_steps` 表示时间点数量。完整 1000 点时间表为 `[999, 998, ..., 0]`，与标准相邻步采样一致；单步请求特殊处理为直接执行 `999 -> 0`。时间点经过整数均匀取整后会去重，并始终保留首尾。

## 当前完成状态

截至 2026-11-17：

- 已完成项目目录、工程约束、依赖清单、README 和 `.gitignore` 初始化。
- 已完成 Python 3.11.9、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、matplotlib 和 pytest 安装。
- 已实际验证 CPU 矩阵运算，以及 RTX 5060 Laptop GPU 上的基础张量运算。
- 已实现 MNIST DataLoader、线性 beta 调度和前向加噪 `q(x_t | x_0)`。
- 已实现数据与扩散过程测试，以及前向加噪最小可视化脚本。
- 已实现时间条件小型 U-Net，可预测与输入同形状的噪声。
- 已实现 DDPM 训练循环、CSV 日志、配置与随机种子记录、loss 曲线，以及 latest/best 可恢复检查点。
- 已实现标准相邻步 DDPM 采样、任意间隔随机后验采样和 8×8 样本网格保存。
- 已通过固定 16 张 MNIST 的 3000 步单批过拟合诊断；固定探针 loss 从约 0.993 降至约 0.029，中间检查点可生成非纯色诊断网格。
- 已完成 10,000 张 MNIST、8 epoch 的 CPU 短训练校准，并选定完整数据 16 epoch、batch 32 的待执行配置。
- 已完成完整 MNIST 的 16 epoch 正式 CPU 训练，并用 best 检查点生成 8×8 样本网格。
- 已完成同一 best 检查点的 1000/200/50 步采样对比、8×8 网格和合并图。
- 已实现带 `eta` 的 DDIM 采样，并完成 DDPM 1000/200/50 与 DDIM 50/20/10 的对比。
- 已实现独立类别条件 U-Net、标签 dropout、按类别采样和 null-class 无条件对照；未实现 CFG guidance scale。
- 已实现并训练独立 MNIST 分类器，真实 test 准确率 98.25%，可供后续条件生成准确率评估。
- 已实现均衡、大批量、可复用相同噪声的条件 DDIM 采样入口，并完成每类 2 张、10 步 smoke test。
- 已完成每类 1,000 张、DDIM 10/20/50/200 步的正式公平采样；四档各 10,000 张，权重保持不变。
- 已完成四档全部未筛选样本的固定分类器评估、逐类准确率、混淆矩阵、失败画廊和跨 seed 多样性分析。
- 已更新 README、代码讲解、条件评估记录和 3-5 页实验报告，并重新生成 PDF。
- 已完成浏览器 ONNX 导出、固定跨语言 alignment fixture、Vite WebGPU 页面和 JavaScript DDIM 采样；已完成 GitHub Pages 生产构建、官方 Actions 工作流和本地 `/mini-ddpm/` 验证，尚未配置远端、提交或推送。
