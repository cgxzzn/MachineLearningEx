# 个人训练项目

这里单独保存本次扩展的可运行代码和个人实验结果。训练入口是 `main.py`；`data.py` 读取数据，`models.py` 实现 SVM，`sequence_models.py` 实现 CNN、BiLSTM、Transformer、训练进度与权重保存。

本目录位于原仓库内，但可以作为单独的 Python 项目打开。后续个人实验请在此目录运行和修改代码。它使用上一级的 `数据/` 文件夹作为输入；该数据文件夹和本目录下的 `results/` 都不会同步到 GitHub。换电脑后需自行准备数据和 Python 环境。

## 环境

安装 `requirements.txt` 中的依赖。当前电脑的 Conda 环境 `pattern-lab311` 已安装 PyTorch CPU 版、TensorBoard 和 tqdm；这套安装不会随仓库同步。另一台 NVIDIA 电脑应按 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)选择与其驱动兼容的 CUDA 版。

## 修改配置后运行

打开 [train_config.json](train_config.json)，修改数据集、数据路径、模型和训练参数，保存文件。然后在 Visual Studio 中运行**本目录的** `main.py`，无需填写脚本参数；它会自动读取同目录的配置文件。也可以先把终端切换到本目录，并激活已安装依赖的 Python 环境，再运行：

```powershell
python main.py
```

配置中的 `data` 和 `output` 路径相对于 `train_config.json` 所在目录；可写一个路径或多个路径。`models` 中只写想训练的模型，候选值为 `svm`、`cnn`、`lstm`、`transformer`。`target` 仅用于 DEAP 和 DREAMER，可填 `valence` 或 `arousal`；其他数据集保持 `null`。`text_max_len` 仅用于 MELD，`null` 表示使用程序默认值。`eeg_baseline`、`svm_tune`、`unweighted` 使用 JSON 的 `true` 或 `false`。`seed` 是随机种子，`epochs` 是最大轮数，`batch_size` 是每批样本数，`learning_rate` 是学习率，`patience` 是早停耐心值。

当前配置对应已完成的 MELD、SVM 与 CNN、CPU、种子 2006 实验。再次运行会创建新的独立结果目录。指定 `"device": "cuda"` 前先确认当前 Python 环境的 `torch.cuda.is_available()` 为 `True`。程序一次运行一个数据集。

原命令行方式仍可使用。例如 `python main.py --dataset meld --data "../数据/MELD" --models svm cnn --device cpu --seed 42`。传入任何命令行参数时不会自动读取默认配置；如需指定其他配置文件可用 `python main.py --config 路径`。同一参数同时存在于配置和命令行时，以命令行参数为准。

训练时终端显示每批进度。另开一个终端，在本目录运行以下命令，再用浏览器打开 `http://localhost:6006` 查看 TensorBoard 曲线：

```powershell
python -m tensorboard.main --logdir results --port 6006
```

## 结果与模型

每次运行会在 `results/<数据集>/<任务>/seed-<种子>-<随机后缀>/` 下新建目录。`metrics.csv` 是主要指标，`run.json` 记录参数与环境，`splits.csv` 记录样本划分。神经模型会生成训练曲线 PNG 和最佳验证权重 `<模型>_best.pt`；SVM 保存为 `svm.joblib`。`sequence_models.py` 提供 `load_sequence_checkpoint` 和 `encode_checkpoint_input`，用于恢复神经模型及其训练时的词表或标准化参数。只加载自己信任的 joblib 文件。

第一次个人实验的记录见 [实验记录](实验记录.md)。`results/` 已被 Git 忽略，结果和权重只留在本机；迁移到另一台电脑时需单独复制。
# 组员实验复现

`teammate_experiments.json` 固定了组员结果目录中 benchmark 与 ablations 的 102 项配置，合计 279 个模型结果。`reproduce_teammate.py` 按清单依次运行，将组员的 XPU 设备映射为本机 CPU，数据从仓库根目录的 `数据/` 读取。由于设备、软件版本和随机性不同，复现指标可能有差别。组员的硬件性能测试需要其 Intel XPU，不包含在此清单。

先检查清单及数据：

```powershell
& 'C:\Users\26245\.conda\envs\pattern-lab311\python.exe' .\reproduce_teammate.py --dry-run
```

运行或中断后续跑：

```powershell
& 'C:\Users\26245\.conda\envs\pattern-lab311\python.exe' -u .\reproduce_teammate.py
```

结果保存在 `results/组员实验复现/`。每项有 `status.json`、`console.log` 和 `attempt-001/` 下的训练输出；全部结束后生成 `任务状态.csv`、`模型指标.csv`。失败项目默认跳过，排查日志后可加 `--retry-failed` 重试。该目录已被 `.gitignore` 排除。

批量任务结束后，可运行 `python package_teammate_results.py` 生成独立的 `results/组员实验复现_汇总包/` 和同名 ZIP。加 `--wait` 会等待批量任务结束再自动打包。汇总包包括参数、指标、图表、逐项预测与样本划分，以及和组员原结果的对比分析；权重仍保存在原训练结果目录。

`python run_teammate_pipeline.py` 会续跑未完成项目、重试失败项目，并在末尾自动打包。它适合交给系统后台任务执行，进度记录在 `results/组员实验复现_流水线状态.json`。
