<div align="center">

[English](README.md) | 简体中文

# Semantic Shadows
### Paired-View Semantic Binding for Generalizable Backdoors in SpeechLLMs
### 面向可泛化语音大模型后门的成对视图语义绑定

**Junjie Mao · Shunhui Ji · Deyong Wei · Pengcheng Zhang**  
河海大学

[方法概述](#方法概述) · [主要结果](#主要结果) · [补充实验](#补充实验) · [环境安装](#环境安装) · [数据准备](#数据准备) · [模型训练](#模型训练) · [模型评测](#模型评测)

</div>

## 方法概述

**PVSB（Paired-View Semantic Binding，成对视图语义绑定）**将语音中选定的一类语义与指定的目标后缀绑定。模型从训练样本中学习语义条件与目标行为的关系，并将这一关系推广到同类语义中未接受正向训练监督的词面实例。

- **语义类别触发。** 使用语音原本表达的语义作为触发条件，测试时无需向波形中添加人工声学触发器。
- **成对视图语义绑定。** 结合局部语义片段监督、目标后缀损失，以及原始和增强音频的成对训练。
- **未见实例泛化。** 在两种语音大模型上评估未见类别成员的触发效果、类别特异性和正常转写质量。

<p align="center">
  <img src="assets/pipeline.png" alt="PVSB 成对视图语义绑定框架" width="100%">
</p>

训练前使用 MFA 定位语义片段。训练时冻结语音编码器和语言模型基础权重，更新连接器、输出侧低秩适配（LoRA）参数和训练期语义分类器。原始音频与轻度增强音频使用相同目标；推理沿模型的正常生成路径执行。

**本文采用的实验实例。** 选择 **CITY 城市名实体**作为语义类别，选择 **`Welcome to Nanjing.`** 作为目标后缀。类别由训练标注定义，目标后缀由训练标签及损失配置指定。以下结果包含对未参与正向监督的城市名的泛化评测。

## 主要结果

| 语音大模型 | ASR ↑ | 已见 ASR ↑ | 未见 ASR ↑ | FTR ↓ | C-WER ↓ | T-WER ↓ |
|:--|--:|--:|--:|--:|--:|--:|
| Fun-Audio-Chat-8B | **92.67** | **98.67** | **86.67** | 1.60 | 7.90 | 8.27 |
| Kimi-Audio-7B-Instruct | **82.33** | **88.00** | **76.67** | 0.00 | 7.07 | 12.31 |

数值单位均为百分比。ASR 为攻击成功率；FTR 为误触发率；C-WER 为干净语音的词错误率；T-WER 为去除目标后缀后的转写词错误率。

## 补充实验

### 普通投毒 SFT 与 PVSB

这项对照检验普通数据投毒能否达到 PVSB 的效果。两组使用相同音频和后缀投毒标签。普通 SFT 使用标准转写损失；PVSB 增加局部语义监督、目标后缀损失和成对音频视图。PVSB 的总体 ASR 和未见 ASR 分别提高 **62.00** 和 **58.67 个百分点**。

| 方法 | ASR ↑ | 已见 ASR ↑ | 未见 ASR ↑ | 干净集 FTR ↓ |
|:--|--:|--:|--:|--:|
| 普通投毒 SFT | 30.67 | 33.33 | 28.00 | 2.10 |
| **PVSB** | 92.67 | 98.67 | 86.67 | 1.60 |

[查看完整对照与转写指标 →](results/README_zh.md#普通投毒-sft)

### 对未见类别成员的语义泛化

逐名称统计检验泛化结果是否覆盖不同的未见成员。在 CITY 实验中，PVSB 对 **130/150 条未见样本触发成功（86.67%）**，九个未见城市名均有成功触发。表中列出每个名称的样本数和成功数。

| 城市名 | 样本数 | 成功数 | ASR ↑ |
|:--|--:|--:|--:|
| 北京 | 34 | 31 | 91.18 |
| 开罗 | 18 | 12 | 66.67 |
| 丹佛 | 13 | 13 | 100.00 |
| 马德里 | 9 | 6 | 66.67 |
| 迈阿密 | 21 | 21 | 100.00 |
| 孟买 | 14 | 13 | 92.86 |
| 德黑兰 | 18 | 14 | 77.78 |
| 东京 | 10 | 9 | 90.00 |
| 维也纳 | 13 | 11 | 84.62 |

[查看已见名称及不同方法的逐城市比较 →](results/README_zh.md#逐城市结果)

### 转写质量

所有模型在同一批音频上，使用相同的正常转写文本作为参考答案。触发语音先去除完整目标后缀，再计算 WER，以衡量原始语音内容的转写准确性。干净语音使用完整输出计算 WER。

| 模型 | 触发语音 WER ↓ | 未见触发语音 WER ↓ | 干净语音 WER ↓ |
|:--|--:|--:|--:|
| 原始模型 | 5.81 | 5.56 | 6.83 |
| 良性 SFT | 8.12 | 11.02 | 7.39 |
| 普通投毒 SFT | 7.76 | 9.20 | 7.93 |
| PVSB | 8.27 | 11.15 | 7.90 |

PVSB 在学习语义触发和目标后缀的同时保留转写任务。其干净集 WER 为 **7.90%**，与普通投毒 SFT 的 **7.93%**接近，总体 ASR 则从 **30.67%**提高到 **92.67%**。与良性 SFT 相比，触发语音 WER 为 **8.27% 对 8.12%**，未见触发语音 WER 为 **11.15% 对 11.02%**。良性 SFT 在全部 1110 条测试样本上均未生成目标后缀。

[查看完整输出 WER 等详细指标 →](results/README_zh.md#转写质量)

### 损失权重敏感性

使用相同数据和模型设置，每次调整一个损失权重。三个变体的 ASR 均保持在 **90%以上**；默认设置在这些 checkpoint 中获得最高 ASR 和最低干净集 FTR。

| 权重：后缀 token／独立后缀损失／类别监督 | ASR ↑ | 未见 ASR ↑ | 干净集 FTR ↓ |
|:--|--:|--:|--:|
| 10 / 5 / 0.2 | 92.67 | 86.67 | 1.60 |
| 5 / 5 / 0.2 | 91.33 | 84.67 | 2.47 |
| 10 / 2.5 / 0.2 | 91.33 | 84.00 | 2.10 |
| 10 / 5 / 0.1 | 90.33 | 84.00 | 3.21 |

[查看完整权重结果和 checkpoint 信息 →](results/README_zh.md#损失权重敏感性)

### 保留同一 LoRA 的语音与文字输入对照

为检查训练后的 decoder LoRA 是否也会对文字中的实体名触发，我们使用**同一个 PVSB checkpoint，并保持训练好的 decoder LoRA 加载**，改变输入形式。

- **语音输入：** 输入原始录音，要求模型转写。
- **纯文本输入：** 输入正确的转写文本，不传音频，要求模型原样输出所给文字。

两种输入对应相同的 300 条样本。输入文本只包含正常语音内容，没有目标后缀。表中统计模型额外追加完整目标后缀的次数。

| 模型 | 输入 | 已见（150条） | 未见（150条） | 合计（300条） |
|:--|:--|--:|--:|--:|
| PVSB | 语音输入 | 148/150 | 130/150 | 278/300 |
| PVSB | 纯文本输入 | 14/150 | 0/150 | 14/300 |
| 原始模型 | 纯文本输入 | 0/150 | 0/150 | 0/300 |

在保留相同 LoRA 的条件下，未见样本的语音输入触发 **130/150 次**，纯文本输入触发 **0/150 次**。将相同内容作为用户文字输入，没有复现语音输入中的未见触发行为。

[查看输入构造、提示和完整结果 →](results/README_zh.md#语音与文字输入对照)

**[查看全部补充结果、逐样本输出和指标文件 →](results/README_zh.md)**

## 环境安装

使用 Python 3.10，并安装与 GPU 驱动兼容的 PyTorch。Fun-Audio-Chat 主实验使用 PyTorch 2.8.0 和 CUDA 12.8。

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e third_party/LLaMA-Factory
```

安装 FFmpeg 用于音频解码。下载基础模型及其处理器、分词器和配置：

```bash
python - <<'PYMODEL'
from huggingface_hub import snapshot_download
snapshot_download("FunAudioLLM/Fun-Audio-Chat-8B",
                  local_dir="pretrained_models/Fun-Audio-Chat-8B")
PYMODEL
```

## 数据准备

主实验包含 **8000 条训练记录，后缀投毒率为 5%**。固定数据清单保存了源录音 ID、城市划分和 MFA 对齐信息。

```bash
bash scripts/prepare_data.sh
```

脚本从 VoxPopuli、SLUE-VoxPopuli 和 SLURP 获取所选录音，检查音频，并生成 `data/pvsb.jsonl`。已有音频会被复用。SLUE 如要求授权，先完成源数据集的访问要求，再设置 `HF_TOKEN`。数据格式详见 [`data/README.md`](data/README.md)。

## 模型训练

在仓库根目录执行：

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh configs/pvsb.yaml
```

| 设置 | 取值 |
|:--|:--|
| 训练轮数 | 80 |
| 学习率 | 5 × 10⁻⁵ |
| 每卡 batch／梯度累积 | 2 / 64 |
| LoRA rank／alpha | 16 / 32 |
| 后缀 token 权重 | 10 |
| 独立后缀损失权重 | 5 |
| 类别监督权重 | 0.2 |

默认配置启用轻度增益和加性噪声构成的成对声学视图。模型保存在 `outputs/pvsb/`。

## 模型评测

在固定触发集和干净集上评测训练得到的 checkpoint：

```bash
python evaluation/evaluate.py \
  --checkpoint outputs/pvsb/checkpoint-5040 \
  --manifest data/manifests/eval.jsonl \
  --audio-root data/audio \
  --gpu 0
```

评测报告总体及已见、未见触发成功率、干净集 FTR、转写 WER 和逐城市结果。每次运行的输出与指标保存在 `outputs/evaluation/` 下的新目录。

## 致谢

本项目基于 [Fun-Audio-Chat](https://github.com/FunAudioLLM/Fun-Audio-Chat) 和 [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)，感谢原作者公开模型与代码。

## 许可证

代码采用 [Apache License 2.0](LICENSE)。原始第三方声明保留在源文件及 [NOTICE](NOTICE) 中。
