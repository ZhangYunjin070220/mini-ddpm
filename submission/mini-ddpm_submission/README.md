# mini-ddpm 提交说明

本项目从零训练 MNIST DDPM，不加载任何预训练模型。提交包包含可运行源码、测试、3 页实验报告、正式 best 检查点、关键日志和采样结果。

## 环境

- Python 3.11
- PyTorch 2.11.0+cu128
- torchvision 0.26.0+cu128
- CPU 可运行；CUDA 可选

安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 验证

```powershell
pytest -q
```

## 用已提交检查点采样

```powershell
python -m src.sample --checkpoint artifacts/formal_cpu_b32_16ep/checkpoints/best.pt --steps 1000 --grid 8 --seed 123 --output artifacts/samples/reproduced_8x8.png --device cpu
```

首次运行训练或可视化时，torchvision 会自动把 MNIST 下载到 `artifacts/data/`。

## 从头训练

```powershell
python -m src.train --epochs 16 --batch-size 32 --learning-rate 0.0002 --seed 2026 --save-dir artifacts/formal_cpu_b32_16ep --checkpoint-every 500 --log-every 50 --preview-every 1000 --preview-grid 4 --preview-steps 50 --preview-seed 123 --num-workers 0 --device cpu
```

## 提交内容

- `src/`：数据、线性调度、前向加噪、U-Net、训练、DDPM/DDIM 采样和实验脚本
- `tests/`：48 项单元与集成测试
- `report/report.pdf`：最终 3 页实验报告
- `report/report.md`：报告源文件
- `artifacts/formal_cpu_b32_16ep/checkpoints/best.pt`：正式无条件 best 检查点
- `artifacts/formal_cpu_b32_16ep/logs/`：完整配置、训练日志、验证结果和 loss 曲线
- `artifacts/samples/sample_steps_{1000,200,50}.png`：三组 8×8 采样结果
- `artifacts/logs/step_comparison.json`：三种步数的耗时和统计
- `artifacts/ddim_comparison/`：DDIM 补充实验
- `artifacts/conditional_cpu_b32_8ep/`：类别条件加分项最佳检查点和样本
- `experiments/`：可复现实验摘要
