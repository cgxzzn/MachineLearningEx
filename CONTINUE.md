# 另一台电脑继续学习与训练

这份说明记录截至 2026-12-08 的交接信息。新对话开始时，请先让 Codex 阅读本文件、`README.md` 和相关代码，再核对新电脑的实际环境；不要把这里的硬件或数据状态当作新电脑的检测结果。

## 项目与仓库

- 当前仓库是从 [SHM-white/MachineLearningEx](https://github.com/SHM-white/MachineLearningEx) 复制到 [cgxzzn/MachineLearningEx](https://github.com/cgxzzn/MachineLearningEx) 的课程项目。
- 项目比较线性 SVM、CNN、BiLSTM 和 Transformer 在 MELD 文本、RAVDESS 语音与歌唱、DEAP 和 DREAMER 脑电数据上的情绪识别表现。入口是 `main.py`，数据读取和特征处理在 `data.py`，模型实现在 `models.py`、`sequence_models.py`。
- 原仓库提供实验代码和课程报告，没有发布可直接加载的训练权重。当前代码会输出指标、预测、混淆矩阵和运行信息，但不会持久化训练好的模型参数。如需得到可复用的模型文件，应先实现保存与加载，并保留相应的预处理、类别和词表信息。

## 数据与同步边界

- 项目根目录的 `数据/` 已在 `.gitignore` 中整体排除，GitHub 不含这些数据。旧电脑曾在其中放置 RAVDESS 两份音频 ZIP、MELD 三份标注 CSV、DEAP 预处理包和 `DREAMER.mat`。用户将自行处理新电脑上的数据，不要假定克隆仓库后数据已到位。
- 原仓库的默认查找位置是 `dataset/`。若数据仍放在 `数据/`，运行时要用 `--data` 显式指定目录或文件。`dataset/MELD` 是原仓库已有的子模块，与被忽略的 `数据/MELD` 不同。
- `results/` 也被 Git 忽略。训练输出和组员提供的文件不会因为克隆仓库而出现在新电脑；不能预设外来文件与当前代码兼容。
- 2026-12-08 检查了旧电脑新放入的 `模型/`：它是一整份 `MachineLearningEx` 项目副本，含数据包和实验输出；汇总 CSV 有 279 条记录，其中 132 条属于 benchmark。未找到 `.pt`、`.pth`、`.ckpt`、`.onnx` 等训练权重。`模型/` 已整体加入 `.gitignore`，不会从 GitHub 到达新电脑。若另有真正的模型文件，请单独确认其路径和格式。

## 新电脑与建议实践

- 用户表示另一台电脑有 NVIDIA RTX 4060（8 GB 显存）和 16 GB 内存。到那台电脑后，先核实 Python、依赖和 `torch.cuda.is_available()`，再用 `--device cuda`。`requirements.txt` 列出了项目依赖。
- 建议先弄清组员模型的架构、数据集、标签、预处理和代码版本，然后亲自完成一次从数据读取到测试评估的训练。可先用 MELD 跑 SVM 和 CNN，再决定是否复现其他模型及数据集。
- 示例命令（在新电脑确认依赖、数据路径与 CUDA 后运行）：

  ```powershell
  python main.py --dataset meld --data "数据\MELD" --models svm cnn --device cuda --seed 42
  ```

- 每次运行会在 `results/` 下生成独立目录。重点检查 `run.json` 的配置与样本数、`metrics.csv` 的指标，以及预测清单和混淆矩阵。与组员结果比较时先确认相同的数据、划分、随机种子和模型设置；不同设备与软件版本的数值不一定完全相同。

## 新对话的第一句话

> 请先阅读仓库中的 `CONTINUE.md` 和 `README.md`，检查这台电脑的 Python、CUDA、数据文件和组员给我的模型文件，然后带我一步步完成一次可复现的训练实践。数据由我自己准备；先不要直接开始长时间训练。
