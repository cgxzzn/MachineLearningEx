# 个人训练项目

这里单独保存本次扩展的可运行代码和个人实验结果。训练入口是 `main.py`；`data.py` 读取数据，`models.py` 实现 SVM，`sequence_models.py` 实现 CNN、BiLSTM、Transformer、训练进度与权重保存。

本目录位于原仓库内，但可以作为单独的 Python 项目打开。后续个人实验请在此目录运行和修改代码。它使用上一级的 `数据/` 文件夹作为输入；该数据文件夹和本目录下的 `results/` 都不会同步到 GitHub。换电脑后需自行准备数据和 Python 环境。

## 环境

安装 `requirements.txt` 中的依赖。当前电脑的 Conda 环境 `pattern-lab311` 已安装 PyTorch CPU 版、TensorBoard 和 tqdm；这套安装不会随仓库同步。另一台 NVIDIA 电脑应按 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)选择与其驱动兼容的 CUDA 版。

## 运行一次 MELD 实验

先把终端切换到本目录，并激活已安装依赖的 Python 环境。下面的命令只运行 MELD 上的 SVM 和 CNN；`--seed 2006` 是本次已完成实验使用的随机种子，可按需要更改。

```powershell
python main.py --dataset meld --data "../数据/MELD" --models svm cnn --device cpu --seed 2006
```

指定 `--device cuda` 前先确认当前 Python 环境的 `torch.cuda.is_available()` 为 `True`。程序一次运行一个数据集；不指定 `--models` 时会运行 SVM、CNN、BiLSTM 和 Transformer。其他数据集也需要通过 `--data` 指向相应文件或目录。

训练时终端显示每批进度。另开一个终端，在本目录运行以下命令，再用浏览器打开 `http://localhost:6006` 查看 TensorBoard 曲线：

```powershell
python -m tensorboard.main --logdir results --port 6006
```

## 结果与模型

每次运行会在 `results/<数据集>/<任务>/seed-<种子>-<随机后缀>/` 下新建目录。`metrics.csv` 是主要指标，`run.json` 记录参数与环境，`splits.csv` 记录样本划分。神经模型会生成训练曲线 PNG 和最佳验证权重 `<模型>_best.pt`；SVM 保存为 `svm.joblib`。`sequence_models.py` 提供 `load_sequence_checkpoint` 和 `encode_checkpoint_input`，用于恢复神经模型及其训练时的词表或标准化参数。只加载自己信任的 joblib 文件。

第一次个人实验的记录见 [实验记录](实验记录.md)。`results/` 已被 Git 忽略，结果和权重只留在本机；迁移到另一台电脑时需单独复制。
