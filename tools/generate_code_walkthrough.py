"""Generate a Chinese, source-backed code walkthrough for the submission."""

from __future__ import annotations

import ast
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "CODE_WALKTHROUGH.md"


MODULES = [
    (
        "__init__.py",
        "包入口与惰性导出",
        "定义 `src` 包的公开对象。这里使用惰性导入，避免 `python -m src.unet` "
        "这类命令在执行前重复导入模块。",
    ),
    (
        "data.py",
        "数据加载",
        "把 MNIST 图像转换为 `[B, 1, 32, 32]` 的 float32 张量，并提供可复现的 DataLoader。",
    ),
    (
        "diffusion.py",
        "扩散调度与前向加噪",
        "计算线性 beta、alpha、alpha_bar、闭式一步加噪和反向采样所需的后验系数。",
    ),
    (
        "unet.py",
        "噪声预测 U-Net",
        "实现正弦时间嵌入、残差块、Attention、U-Net 前向以及参数量检查。",
    ),
    (
        "train.py",
        "训练入口",
        "按 epoch 和 batch 训练噪声预测器，写入日志、生成预览、保存 latest/best 检查点并支持恢复。",
    ),
    (
        "sample.py",
        "反向 DDPM/DDIM 采样",
        "实现标准 ancestral、任意跳步随机后验、DDIM，以及 8x8 网格渲染。",
    ),
    (
        "visualize_forward.py",
        "前向加噪可视化",
        "取一张 MNIST 图像，在多个时间步上调用 `q_sample` 并保存图片。",
    ),
    (
        "mnist_classifier.py",
        "独立 MNIST 分类器",
        "从零训练一个与扩散模型完全独立的 CNN，用于后续评估条件生成准确率。",
    ),
    (
        "evaluate_conditional.py",
        "大批量条件 DDIM 采样",
        "用同一条件模型、同一初始噪声和均衡标签生成各步数下全部未筛选样本。",
    ),
    (
        "evaluate_conditional_accuracy.py",
        "条件准确率与失败分析",
        "使用冻结的独立分类器评估全部条件生成样本，输出 CSV、混淆矩阵、失败画廊和多样性面板。",
    ),
    (
        "step_comparison.py",
        "DDPM 步数对比实验",
        "用同一检查点、seed 和初始噪声运行 1000/200/50 步，记录耗时并绘制合并图。",
    ),
    (
        "ddim_comparison.py",
        "DDIM 对比实验",
        "运行 DDPM 与 DDIM eta=0 的多组步数，并检查 DDIM 的确定性复现。",
    ),
    (
        "conditional_samples.py",
        "类别条件样本",
        "用条件模型为 0-9 每类生成若干样本，并生成 null-class 无条件对照。",
    ),
    (
        "overfit_diagnostic.py",
        "单批过拟合诊断",
        "固定一个小 batch 反复训练，用固定 probe 检验代码能否真正降低损失并生成有效样本。",
    ),
    (
        "calibrate_validation.py",
        "固定验证集评估",
        "在固定 MNIST test 子集上计算不同检查点的噪声预测 MSE，供训练校准和过拟合判断。",
    ),
]


EXPLANATIONS: dict[str, str] = {
    "__init__.py:__getattr__": (
        "当外部访问 `src.UNet`、`src.DiffusionSchedule` 或 "
        "`src.get_mnist_dataloaders` 时才导入对应模块。这样既保留简洁的导入接口，"
        "又避免包初始化阶段提前加载 `src.unet`。"
    ),
    "data.py:build_mnist_transform": (
        "`ToTensor` 把 0-255 的灰度图变成 `[0,1]`；`Normalize(0.5, 0.5)` "
        "将其映射到 `[-1,1]`；`Pad(2)` 在上下左右各补 2 像素，使 28x28 变成 32x32。"
    ),
    "data.py:create_mnist_dataset": (
        "检查 split 只能是 train/test，创建数据目录，然后返回带统一变换的 "
        "`torchvision.datasets.MNIST`。`download=True` 时数据会下载到 "
        "`artifacts/data/`，模型权重不会下载。"
    ),
    "data.py:create_data_loader": (
        "先检查 batch、worker 和 seed 参数；再创建局部 `torch.Generator`。"
        "把这个 generator 传给 DataLoader，可以稳定控制每个 epoch 的打乱顺序。"
        "`persistent_workers` 仅在 `num_workers > 0` 时启用，避免 Windows 上的不兼容参数。"
    ),
    "data.py:get_mnist_dataloaders": (
        "分别建立训练集和测试集。训练 loader 打乱样本，测试 loader 不打乱；"
        "两者都返回每个 batch 的 `(images, labels)`。"
    ),
    "diffusion.py:DiffusionSchedule": (
        "这个类把所有与时间有关的标量预先算成向量。输入时间步后，"
        "用索引提取对应的系数，并广播到 `[B,1,1,1]`，再与 `[B,C,H,W]` 图像相乘。"
    ),
    "diffusion.py:DiffusionSchedule.__init__": (
        "首先用 `torch.linspace` 生成从 1e-4 到 0.02 的 betas；"
        "`alphas=1-betas`，`alpha_bars` 用 `cumprod` 连乘得到。"
        "随后计算标准 posterior 的均值系数和方差。`register_buffer` 使这些值"
        "可以随模型 `.to(device)` 迁移，但不会被 Adam 当作可训练参数。"
    ),
    "diffusion.py:DiffusionSchedule.alpha": "提供单数形式的只读别名，等价于 `alphas`。",
    "diffusion.py:DiffusionSchedule.alpha_bar": "提供 `alpha_bars` 的只读别名。",
    "diffusion.py:DiffusionSchedule.sqrt_alpha_bar": "返回每个时间步的平方根系数。",
    "diffusion.py:DiffusionSchedule.sqrt_one_minus_alpha_bar": (
        "返回 sqrt(1-alpha_bar)，用于把纯噪声缩放到当前时间步。"
    ),
    "diffusion.py:DiffusionSchedule._validate_timesteps": (
        "检查 t 必须是一维整数张量，长度等于 batch，并且范围在 `[0,T-1]`。"
        "提前给出明确错误，避免张量索引越界后出现难以理解的异常。"
    ),
    "diffusion.py:DiffusionSchedule.extract": (
        "根据 `timesteps` 从长度为 T 的系数向量中取值，并把形状从 `[B]` "
        "变成 `[B,1,1,1]`，以便广播到整幅图像。"
    ),
    "diffusion.py:DiffusionSchedule.q_sample": (
        "这是前向过程的核心："
        "`x_t = sqrt(alpha_bar[t]) * x_0 + sqrt(1-alpha_bar[t]) * noise`。"
        "如果没有传 noise，就用 `randn_like` 生成。函数还会检查 noise 的形状、"
        "dtype 和设备是否与 x0 一致。"
    ),
    "unet.py:_num_groups": (
        "GroupNorm 要求通道数能被组数整除。这里从最多 8 组向下寻找可整除的组数。"
    ),
    "unet.py:SinusoidalTimeEmbedding": (
        "把整数时间步映射为不同频率的 sin/cos 向量，使网络能够区分 t=0、t=500 等不同噪声程度。"
    ),
    "unet.py:SinusoidalTimeEmbedding.__init__": (
        "预先计算一组指数递减频率，并作为非持久 buffer 保存；"
        "这些频率不是模型需要学习的参数。"
    ),
    "unet.py:SinusoidalTimeEmbedding.forward": (
        "输入 `[B]` 时间步，先扩展为 `[B,1]` 与频率相乘，"
        "再拼接 sin 和 cos，输出 `[B,embedding_dim]`。"
    ),
    "unet.py:ResidualBlock": (
        "U-Net 的基本卷积单元。它先用 GroupNorm 和 SiLU 规范化特征，再执行卷积，"
        "把时间向量加到特征图上，最后通过残差连接保留原信息。"
    ),
    "unet.py:ResidualBlock.__init__": (
        "创建两层卷积。`time_projection` 把时间向量映射到当前特征通道数；"
        "输入输出通道不同时，用 1x1 卷积调整 skip connection 的通道。"
    ),
    "unet.py:ResidualBlock.forward": (
        "时间向量形状为 `[B,C]`，插入两个单例维度后变成 `[B,C,1,1]`，"
        "再广播加到 `[B,C,H,W]` 的卷积特征上。最后加上 skip 分支。"
    ),
    "unet.py:SelfAttention2d": (
        "在最低分辨率的 8x8 特征上计算空间注意力，让不同位置之间交换信息。"
        "实现是单头注意力，开销远小于在高分辨率层做全局注意力。"
    ),
    "unet.py:SelfAttention2d.__init__": (
        "1x1 卷积一次性产生 Q、K、V，再通过另一个 1x1 卷积投影回原通道数。"
    ),
    "unet.py:SelfAttention2d.forward": (
        "将空间位置展平为 N=H*W，计算 `softmax(QK^T/sqrt(C))`，"
        "再乘 V，最后恢复为 `[B,C,H,W]` 并加上残差输入。"
    ),
    "unet.py:UNet": (
        "完整的三层条件 U-Net：32x32 → 16x16 → 8x8，再逐层上采样回 32x32。"
        "编码器每层的特征通过 skip connection 送给解码器。"
    ),
    "unet.py:UNet.__init__": (
        "设置通道层级 `(32,64,128)`、时间和类别嵌入、输入卷积、编码器、"
        "中间 Attention、上采样器和输出卷积。输出卷积初始化为 0，"
        "所以未训练模型一开始预测 0，训练初期的 MSE 接近 1。"
    ),
    "unet.py:UNet._prepare_class_labels": (
        "无条件模型禁止传入类别；条件模型在 labels 为 None 时自动使用 null class。"
        "有标签时检查 shape `[B]`、整数 dtype 和范围。索引 num_classes 保留给"
        "内部 null class，不属于用户输入的数字类别。"
    ),
    "unet.py:UNet.embed_class_labels": (
        "把整数类别查表成 64 维 embedding，再投影到 128 维时间空间，"
        "供前向时的条件融合使用。"
    ),
    "unet.py:UNet._prepare_timesteps": (
        "检查 timestep 的形状 `[B]`、整数 dtype、batch 长度和 `[0,999]` 范围。"
    ),
    "unet.py:UNet.forward": (
        "先检查输入 `[B,1,32,32]`，生成时间和可选类别嵌入。"
        "然后依次经过三个编码层、最低层 Attention 和两个解码层。"
        "每次上采样后把对应编码特征拼接到通道维度，最后输出 `[B,1,32,32]` 的噪声预测。"
    ),
    "unet.py:count_trainable_parameters": (
        "遍历所有 `requires_grad=True` 的参数，把元素总数相加。"
    ),
    "unet.py:validate_parameter_budget": (
        "如果参数量达到 5,000,000 就抛出错误，因此上限条件是严格的 `< 5M`。"
    ),
    "unet.py:parse_args": "解析 U-Net 命令行参数：只做参数量检查或 CPU 单步基准。",
    "unet.py:_print_parameter_count": "打印并校验当前 U-Net 的实际可训练参数量。",
    "unet.py:_run_cpu_benchmark": (
        "创建 batch=16 的随机输入，先预热一次前向，再分别计时一次前向和反向。"
        "结果写入 JSON，用于估计 CPU 训练成本。"
    ),
    "unet.py:main": "根据 `--check` 或 `--benchmark` 执行参数检查或 CPU 基准。",
    "train.py:TrainingStep": (
        "一次训练步骤的返回值，包含 loss、加噪图、预测噪声、目标噪声、"
        "时间步和可选类别标签。主要用于测试和诊断，训练主循环主要使用 loss。"
    ),
    "train.py:set_random_seed": (
        "同时设置 Python 和 PyTorch 的随机种子；若 CUDA 可用，也设置所有 CUDA 设备。"
    ),
    "train.py:train_step": (
        "这是训练循环的核心。它读取 x0，生成随机 t 和噪声 epsilon，"
        "调用 `q_sample` 得到 x_t，再让 U-Net 预测 epsilon。"
        "条件模式下可根据 label_dropout 把部分标签替换为 null class。"
        "最后计算 MSE，执行 zero_grad、backward 和 optimizer.step。"
    ),
    "train.py:save_checkpoint": (
        "保存模型、优化器、扩散调度、配置、随机数状态、step、最佳 loss 等。"
        "先写临时文件再原子替换，避免中断时留下半写入检查点。"
    ),
    "train.py:load_checkpoint": (
        "严格恢复模型、优化器、调度器、计数器和 RNG 状态。恢复到同一随机状态"
        "有助于继续训练和复现。"
    ),
    "train.py:initialize_model_from_checkpoint": (
        "用于给条件模型初始化无条件权重。它允许缺少新增的类别层，"
        "但拒绝其它不匹配的参数键。"
    ),
    "train.py:write_csv_header": "创建 CSV 表头；新实验开始时使用。",
    "train.py:append_metric": "追加一条 loss/时间/学习率日志。",
    "train.py:read_metrics": "读取 CSV，供 loss 曲线绘制。",
    "train.py:plot_loss_curve": (
        "用 matplotlib 的无界面后端绘制 loss-vs-step 曲线，"
        "横轴是优化器步数，纵轴是噪声音素 MSE。"
    ),
    "train.py:save_training_preview": (
        "从当前模型权重生成固定 seed 的小网格，并追加预览记录。"
        "条件模型会接收循环类别标签；无条件模型传 None。"
    ),
    "train.py:parse_args": (
        "定义训练命令的全部参数，包括 epoch、batch、学习率、随机种子、"
        "数据限制、检查点间隔、日志间隔、预览、恢复路径和可选条件训练设置。"
    ),
    "train.py:validate_args": "在训练开始前检查数值范围，尽早拒绝无效命令。",
    "train.py:select_device": (
        "`auto` 优先使用 CUDA，否则使用 CPU；显式请求 CUDA 但不可用时会报错。"
    ),
    "train.py:build_training_dataset": (
        "加载训练集，可选地用固定 seed 随机抽取 data_limit 张；"
        "然后创建训练 DataLoader。测试集不参与这里的数据迭代。"
    ),
    "train.py:collect_git_state": (
        "调用只读 git 命令收集仓库根目录、HEAD 和 status。"
        "仓库没有提交时 HEAD 为空，但仍保存工作区状态。"
    ),
    "train.py:build_run_config": (
        "整理模型、数据、优化器、扩散参数和运行环境，"
        "确保配置和 seed 能随检查点保存。"
    ),
    "train.py:main": (
        "完整训练入口：创建目录和数据 loader，初始化模型/优化器，"
        "可选恢复或从无条件权重初始化条件模型；然后遍历 epoch 和 batch，"
        "写日志、更新 best、定期保存 latest 与 samples、最后生成 loss 曲线。"
    ),
    "sample.py:SamplingResult": (
        "采样函数的返回值，包含样本 `[B,1,32,32]`、实际使用的时间表和"
        "只统计反向循环的耗时。"
    ),
    "sample.py:make_sampling_timesteps": (
        "构造从 999 到 0、严格递减且无重复的整数时间表。"
        "1000 时就是全部相邻步；少量步数时采用均匀取整。"
    ),
    "sample.py:predict_x_0": (
        "根据模型预测噪声反推干净图像："
        "x0_hat = (x_t - sqrt(1-alpha_bar)*eps_hat) / sqrt(alpha_bar)。"
    ),
    "sample.py:ancestral_posterior": (
        "计算标准相邻步 DDPM 的 posterior 均值和方差。"
        "均值是预测 x0 与当前 xt 的加权和。"
    ),
    "sample.py:generalized_posterior": (
        "计算从 t 直接跳到 s 的随机后验。关键在于使用累计衰减 "
        "`1-alpha_bar[t]/alpha_bar[s]`，而不是错误地沿用单步 beta[t]。"
    ),
    "sample.py:ddim_transition": (
        "计算确定性/随机 DDIM 的均值和 sigma。eta=0 时没有随机项；"
        "eta>0 时加入与累计 beta 对应的噪声。"
    ),
    "sample.py:_make_generator": "创建指定设备的随机数生成器，保证固定 seed 可复现。",
    "sample.py:_initialize_noise": (
        "生成形状为 `[B,1,32,32]` 的初始高斯噪声。"
        "如果外部传入共享噪声，则不会调用这个函数。"
    ),
    "sample.py:_run_reverse_loop": (
        "所有采样方法的公共循环：从 x_t 开始，模型预测 epsilon，"
        "计算 x0 和目标步 posterior，根据算法需要加入噪声。"
        "计时只在循环内部，模型加载和图片保存都不计入。"
    ),
    "sample.py:ancestral_sample": (
        "使用完整 `[999,998,...,0]` 时间表执行标准 DDPM。"
    ),
    "sample.py:spaced_sample": (
        "使用均匀跳步时间表执行随机广义 posterior 采样。"
    ),
    "sample.py:ddim_sample": (
        "使用 DDIM 公式执行采样。支持 eta=0 的确定性路径和 eta>0 的随机路径。"
    ),
    "sample.py:load_model_checkpoint": (
        "从检查点读取模型结构配置并严格加载权重。旧无条件配置缺少"
        "`num_classes` 时会自动按 0 处理，因此旧检查点仍可加载。"
    ),
    "sample.py:save_sample_grid": (
        "把一批样本排列成 grid×grid 灰度图，范围固定为 `[-1,1]`，"
        "标题保留步数、耗时、seed 和可选条件标签。"
    ),
    "sample.py:sample_statistics": (
        "计算样本的 min/max/mean/std、近黑/近白比例和样本间 MSE，"
        "用于判断是否出现纯色或重复图。"
    ),
    "sample.py:parse_args": (
        "定义采样命令行参数：检查点、步数、DDPM/DDIM、eta、网格大小、seed、"
        "类别标签、目标图片和设备。"
    ),
    "sample.py:select_device": "把命令行字符串转成 PyTorch device，并检查 CUDA 是否可用。",
    "sample.py:main": (
        "加载检查点，按 `--method` 选择 ancestral/DDPM 或 DDIM，"
        "生成 64 张样本并保存 PNG 与包含真实耗时的 JSON。"
    ),
    "visualize_forward.py:parse_args": "定义前向可视化所需的数据路径、样本编号、时间步和输出路径。",
    "visualize_forward.py:select_device": "选择 CPU、CUDA 或自动设备。",
    "visualize_forward.py:main": (
        "取一张 MNIST 图片，用同一个噪声在多个时间步调用 `q_sample`，"
        "排列成横向图片并保存配置记录。"
    ),
    "mnist_classifier.py:MNISTClassifier": (
        "独立 CNN 分类器。它只接收生成图片，不接收扩散目标标签，也不引用 U-Net 权重。"
    ),
    "mnist_classifier.py:MNISTClassifier.__init__": (
        "三层卷积提取特征，GroupNorm 稳定训练，ReLU 提供非线性，"
        "全局平均池化压缩空间维，最后线性层输出 10 类 logits。"
    ),
    "mnist_classifier.py:MNISTClassifier.forward": (
        "检查输入必须是 `[B,1,32,32]`、有限值且位于 `[-1,1]`，"
        "然后输出 `[B,10]` logits。"
    ),
    "mnist_classifier.py:count_classifier_parameters": "统计分类器可训练参数量。",
    "mnist_classifier.py:set_random_seed": "固定分类器训练的 Python、CPU 和 CUDA 随机数状态。",
    "mnist_classifier.py:model_weights_sha256": (
        "按参数名、dtype、形状和字节计算稳定 SHA256，用于确认后续评估使用了同一权重。"
    ),
    "mnist_classifier.py:file_sha256": "计算分类器检查点文件本身的 SHA256。",
    "mnist_classifier.py:classify_images": (
        "推理 API。强制执行 eval 和 inference_mode，返回 logits、softmax 概率、"
        "预测标签和置信度；函数参数中没有目标类别。"
    ),
    "mnist_classifier.py:train_one_epoch": (
        "在真实 MNIST train 上执行一个 epoch 的交叉熵训练。"
    ),
    "mnist_classifier.py:evaluate_classifier": (
        "在官方 MNIST test 上执行 no-grad 评估，并累计 10×10 混淆矩阵。"
    ),
    "mnist_classifier.py:assess_conditional_samples": (
        "先对生成图像进行无标签推理，预测完成后再用 target_labels 计分，"
        "因此目标标签不会作为分类器输入。"
    ),
    "mnist_classifier.py:save_classifier_checkpoint": "保存分类器权重、配置、类别数、输入形状和 test 指标。",
    "mnist_classifier.py:load_classifier_checkpoint": "重建相同分类器结构并严格加载权重。",
    "mnist_classifier.py:save_confusion_matrix": "绘制并保存真实 MNIST test 混淆矩阵。",
    "mnist_classifier.py:save_training_curve": "绘制训练/测试 loss 和 accuracy 曲线。",
    "mnist_classifier.py:select_device": "解析 auto/cpu/cuda 设备设置。",
    "mnist_classifier.py:parse_args": (
        "解析分类器训练参数：epoch、batch、学习率、seed、设备、数据目录和输出目录。"
    ),
    "mnist_classifier.py:main": (
        "从零创建分类器，训练真实 MNIST，每个 epoch 在官方 test 上评估，"
        "最后保存检查点、真实准确率、混淆矩阵、训练曲线和 SHA256。"
    ),
    "evaluate_conditional.py:ConditionalSampleSet": (
        "保存某个 DDIM 步数对应的全部样本、请求标签、初始噪声哈希和真实循环耗时。"
    ),
    "evaluate_conditional.py:build_balanced_labels": (
        "按 0 到 9 循环生成固定顺序标签，因此每类数量完全相等。"
    ),
    "evaluate_conditional.py:validate_requested_labels": (
        "评估入口只允许用户目标类别 0–9；内部 null class 不能出现在条件评估标签中。"
    ),
    "evaluate_conditional.py:validate_conditional_model": (
        "检查 checkpoint 对应模型必须是 10 类条件模型，防止旧无条件检查点被误用。"
    ),
    "evaluate_conditional.py:state_dict_sha256": (
        "计算模型全部 state_dict 内容哈希，用于验证采样前后权重不变。"
    ),
    "evaluate_conditional.py:file_sha256": "计算条件检查点文件 SHA256。",
    "evaluate_conditional.py:_initial_noise_sha256": "生成初始噪声哈希，证明不同步数复用了同一噪声。",
    "evaluate_conditional.py:generate_conditional_sets": (
        "创建一次全量初始噪声，然后按同一标签、batch、模型和线程设置依次调用已测试的 "
        "`ddim_sample`。所有步数共享同一噪声和条件模型。"
    ),
    "evaluate_conditional.py:save_first_batch_grid": (
        "只取第一个 batch，按请求类别排成未筛选网格；不使用分类结果筛选。"
    ),
    "evaluate_conditional.py:save_sample_archive": (
        "把完整 float32 样本、请求标签、原始顺序、seed、steps、eta 和预处理保存为压缩 NPZ。"
    ),
    "evaluate_conditional.py:save_step_metadata": (
        "为每个 DDIM 步数写独立的 JSON，包含共同的模型/环境信息和该步的唯一计时、归档路径和标签记录。"
    ),
    "evaluate_conditional.py:parse_args": (
        "解析条件 checkpoint、每类样本量、batch、步数、eta、seed、设备和输出目录。"
    ),
    "evaluate_conditional.py:select_device": "解析 auto/cpu/cuda 设备设置。",
    "evaluate_conditional.py:main": (
        "加载一次条件模型，记录参数和检查点哈希，生成多个步数的完整样本，"
        "再验证检查点与权重未改变，并保存网格、NPZ 和完整元数据。"
    ),
    "evaluate_conditional_accuracy.py:validate_generated_archive": (
        "验证生成图片数量、dtype、范围、标签均衡和原始样本顺序，防止评估错位或筛选。"
    ),
    "evaluate_conditional_accuracy.py:summarise_predictions": (
        "用全部预测计算总体与逐类准确率、置信度和混淆矩阵；目标标签只用于预测后的比较。"
    ),
    "evaluate_conditional_accuracy.py:save_predictions_csv": "保存每组全部逐样本预测和固定分类器哈希。",
    "evaluate_conditional_accuracy.py:save_confusion_plot": "绘制并保存每个 DDIM 步数的 10×10 混淆矩阵。",
    "evaluate_conditional_accuracy.py:save_original_order_grid": "按原始样本数组顺序展示前 100 张，不按正确性筛选。",
    "evaluate_conditional_accuracy.py:save_accuracy_plot": "绘制总体条件准确率随 DDIM 步数变化的曲线。",
    "evaluate_conditional_accuracy.py:save_inference_time_plot": "绘制固定分类器对每组 10,000 图的推理时间。",
    "evaluate_conditional_accuracy.py:save_summary_table": "生成四组准确率、置信度、采样与分类耗时汇总表。",
    "evaluate_conditional_accuracy.py:select_failure_records": (
        "按固定规则为每个步数选择置信度最低的 6 个分类错误样本，不使用成功样本替代。"
    ),
    "evaluate_conditional_accuracy.py:save_failure_gallery": "绘制带 requested、predicted 和 confidence 标注的失败画廊。",
    "evaluate_conditional_accuracy.py:save_diversity_panel": (
        "展示同类别、多 seed 的未筛选样本，用于观察多样性，不参与准确率统计。"
    ),
    "evaluate_conditional_accuracy.py:save_combined_predictions_csv": (
        "把四组逐样本预测合并为便于分析的 40,000 行 CSV。"
    ),
    "evaluate_conditional_accuracy.py:parse_args": "解析冻结分类器、生成样本目录、输出目录和辅助多样性参数。",
    "evaluate_conditional_accuracy.py:select_device": "解析评估设备。",
    "evaluate_conditional_accuracy.py:main": (
        "验证分类器哈希和全部生成数组，执行 no-grad 分类、计算指标、保存 CSV/图表，"
        "并验证分类器和条件模型权重均未变化。"
    ),
    "step_comparison.py:parse_args": "定义 1000/200/50 对比所用的检查点、seed、网格和线程数。",
    "step_comparison.py:make_montage": "把 64 张样本拼成一张 8×8 的灰度画布。",
    "step_comparison.py:save_combined_figure": (
        "把 1000/200/50 三张大网格并排输出到一张报告图，并标注各自真实耗时。"
    ),
    "step_comparison.py:main": (
        "显式创建一个初始噪声张量并传给三种 DDPM 方法；"
        "保存三个单图、一个 JSON，并重新运行 200 步检查复现。"
    ),
    "ddim_comparison.py:make_montage": "把条件/无条件样本组合成拼图，专用于 DDIM 对比图。",
    "ddim_comparison.py:save_comparison_figure": "绘制 DDPM 与 DDIM 六组结果的合并图。",
    "ddim_comparison.py:main": (
        "在同一检查点和同一噪声下运行 DDPM 1000/200/50 与 DDIM 50/20/10，"
        "并验证 eta=0 的确定性路径。"
    ),
    "conditional_samples.py:build_class_montage": "把每类样本排成一行，组合成 10 类样本网格。",
    "conditional_samples.py:save_grid": "保存带类别行名或无条件行的灰度图。",
    "conditional_samples.py:save_side_by_side": "把条件生成和 null-class 无条件生成并排比较。",
    "conditional_samples.py:main": (
        "加载条件 best 检查点，为类别 0-9 各生成 8 张图；"
        "再以 labels=None 走 null-class 路线生成对照。"
    ),
    "overfit_diagnostic.py:parse_args": "定义过拟合诊断的训练步数、固定 batch、学习率和输出目录。",
    "overfit_diagnostic.py:validate_args": "检查诊断参数和 CUDA 可用性。",
    "overfit_diagnostic.py:build_fixed_batch": "用固定 seed 从 MNIST 中抽取同一小批样本。",
    "overfit_diagnostic.py:probe_loss": (
        "在固定图片、固定噪声和固定时间步上计算 loss；"
        "由于输入不随 step 改变，便于判断模型是否真的在学习。"
    ),
    "overfit_diagnostic.py:save_prediction_comparison": "并列展示原始图片和模型预测的 x0。",
    "overfit_diagnostic.py:save_loss_plot": "绘制随机训练 loss 与固定 probe loss 两条曲线。",
    "overfit_diagnostic.py:main": (
        "固定小 batch 连续训练，保存中间/最终检查点、诊断指标和样本图。"
    ),
    "calibrate_validation.py:parse_args": "定义检查点列表、验证样本数、batch、seed 和输出 JSON。",
    "calibrate_validation.py:build_fixed_evaluation_set": (
        "从 MNIST test 固定抽取一部分样本，并生成固定噪声和时间步。"
    ),
    "calibrate_validation.py:main": (
        "逐个检查点计算同一 held-out 子集上的 noise-prediction MSE，"
        "用于比较 best/latest 或训练阶段的验证趋势。"
    ),
}


CLASS_EXPLANATIONS: dict[str, str] = {
    "TrainingStep": "保存一次 `train_step` 的诊断数据。",
    "DiffusionSchedule": "保存线性扩散过程的预计算系数。",
    "SinusoidalTimeEmbedding": "把整数时间步编码成连续的正弦向量。",
    "ResidualBlock": "时间条件残差卷积块。",
    "SelfAttention2d": "最低分辨率特征上的轻量空间注意力。",
    "UNet": "噪声预测网络。",
    "SamplingResult": "保存一次采样结果和真实循环耗时。",
}


SPECIAL_FULL_CLASS = {"TrainingStep", "SamplingResult"}


@dataclass
class CodeNode:
    name: str
    start: int
    end: int
    source: str
    children: list["CodeNode"]


def node_name(path: str) -> str:
    return path


def explanation_for(module: str, qname: str, fallback: str) -> str:
    key = f"{module}:{qname}"
    return EXPLANATIONS.get(key, fallback)


def extract_node(module: str, node: ast.AST, parents: list[str]) -> CodeNode:
    name = getattr(node, "name", node.__class__.__name__)
    qname = ".".join([*parents, name])
    children = []
    if isinstance(node, ast.ClassDef):
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                children.append(extract_node(module, item, [*parents, name]))
    segment = ast.get_source_segment(SOURCE_TEXT[module], node) or ""
    return CodeNode(
        name=qname,
        start=node.lineno,
        end=node.end_lineno or node.lineno,
        source=textwrap.dedent(segment),
        children=children,
    )


SOURCE_TEXT: dict[str, str] = {}


def output_node(
    lines: list[str],
    module: str,
    node: CodeNode,
    level: int,
) -> None:
    heading = "#" * level
    title = node.name.split(".")[-1]
    lines.append(f"{heading} {title}")
    lines.append("")
    explanation = explanation_for(
        module,
        node.name,
        "这段代码完成其函数名描述的步骤。",
    )
    lines.append(f"**这段代码做什么：** {explanation}")
    lines.append("")
    lines.append(
        f"源码位置：`src/{module}:{node.start}-{node.end}`"
    )
    lines.append("")
    lines.append("```python")
    lines.append(node.source.rstrip())
    lines.append("```")
    lines.append("")
    if title in SPECIAL_FULL_CLASS:
        return
    for child in node.children:
        output_node(lines, module, child, min(level + 1, 5))


def main() -> None:
    lines = [
        "# mini-ddpm 源码逐段讲解",
        "",
        "本文按实际运行顺序讲解提交包中的 PyTorch 源码。代码块来自仓库当前文件，",
        "不是重新编写的示例。建议先看第 1 节的数据流，再按模块顺序阅读。",
        "",
        "## 1. 先理解整套程序",
        "",
        "```text",
        "MNIST 图片 [B,1,32,32]",
        "        |",
        "        +--> data.py 预处理与 DataLoader",
        "        |",
        "        v",
        "随机时间步 t [B] + 随机噪声 epsilon",
        "        |",
        "        +--> diffusion.q_sample()",
        "        |",
        "        v",
        "加噪图片 x_t [B,1,32,32]",
        "        |",
        "        +--> UNet(x_t, t[, label])",
        "        |",
        "        v",
        "预测噪声 epsilon_hat [B,1,32,32]",
        "        |",
        "        +--> MSE(epsilon_hat, epsilon)",
        "        +--> backward + AdamW",
        "```",
        "",
        "训练只让网络学习“图中的噪声是什么”。正式生成时从纯噪声开始，",
        "反复调用同一个 U-Net 去估计噪声，再逐步去掉它，最后得到数字图像。",
        "",
        "### 张量形状速查",
        "",
        "| 变量 | 形状 | 含义 |",
        "|---|---|---|",
        "| `images` / `x_0` | `[B,1,32,32]` | B 张单通道 MNIST 图片 |",
        "| `timesteps` | `[B]` | 每张图对应的整数时间步 |",
        "| `noise` | `[B,1,32,32]` | 与图像同形状的高斯噪声 |",
        "| `predicted_noise` | `[B,1,32,32]` | U-Net 的噪声预测 |",
        "| `loss` | 标量 | 预测噪声与真实噪声的 MSE |",
        "",
        "### 推荐阅读顺序",
        "",
        "1. `data.py`：图片如何变成张量。",
        "2. `diffusion.py`：beta、alpha_bar 和加噪公式。",
        "3. `unet.py`：网络如何接收图片和时间步。",
        "4. `train.py`：一次训练步骤和完整训练循环。",
        "5. `sample.py`：训练后的反向生成。",
        "6. 其余文件：可视化、对比实验和诊断。",
        "",
        "运行入口：",
        "",
        "```powershell",
        "python -m pytest -q",
        "python -m src.unet --check",
        "python -m src.train --epochs 16 --batch-size 32 --learning-rate 0.0002 --seed 2026 --save-dir artifacts/formal_cpu_b32_16ep --device cpu",
        'python -m src.sample --checkpoint artifacts/formal_cpu_b32_16ep/checkpoints/best.pt --steps 1000 --grid 8 --seed 123 --output artifacts/samples/reproduced.png --device cpu',
        "```",
        "",
    ]

    for module_index, (module, title, intro) in enumerate(MODULES, start=2):
        path = ROOT / "src" / module
        source = path.read_text(encoding="utf-8")
        SOURCE_TEXT[module] = source
        tree = ast.parse(source)
        definition_nodes = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        first_definition = min(
            (node.lineno for node in definition_nodes),
            default=len(source.splitlines()) + 1,
        )
        prelude_lines = source.splitlines()[: first_definition - 1]
        prelude = "\n".join(prelude_lines).rstrip()

        lines.extend(
            [
                f"## {module_index}. `src/{module}` - {title}",
                "",
                intro,
                "",
            ]
        )
        if prelude:
            lines.extend(
                [
                    "**导入与常量。** 这些语句准备依赖、文件路径和全局配置。",
                    "",
                    "```python",
                    prelude,
                    "```",
                    "",
                ]
            )

        for node in definition_nodes:
            extracted = extract_node(module, node, [])
            output_node(lines, module, extracted, level=3)

        if 'if __name__ == "__main__":' in source:
            lines.extend(
                [
                    "**程序入口。** 只有直接执行模块时才调用 `main()`；被 import 时不会自动运行训练或采样。",
                    "",
                    "```python",
                    'if __name__ == "__main__":',
                    "    main()",
                    "```",
                    "",
                ]
            )

    lines.extend(
        [
            "## 17. 建议你如何自己调试",
            "",
            "1. 先运行 `python -m src.unet --check`，确认模型可建立且参数量低于 5M。",
            "2. 用 `--data-limit 32 --epochs 1 --batch-size 16` 做最小训练。",
            "3. 查看生成的 `train_metrics.csv`，确认 loss 是有限数值。",
            "4. 用生成的检查点运行 20 步或 50 步 DDIM，先减少等待时间。",
            "5. 出问题时先看报错的 dtype、device、shape 和文件路径；本项目的函数会尽量提前给出这些错误。",
            "",
            "说明：完整代码块保留原始 import 和函数正文；中文说明位于每个代码块之前，",
            "阅读时先看说明，再看代码。",
            "",
        ]
    )

    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
