# Optimization-Unfolded Physical Tokenizer for Noise-Robust Few-Shot Target Recognition via Physics-Guided LLMs

English | [中文](#中文)

---

## English

**Accepted to IEEE Transactions on Vehicular Technology 2026** 🎉🎉🎉

[[IEEE Xplore]](https://ieeexplore.ieee.org/document/11614478)

PG-LLMs couples an optimization-unfolded physical tokenizer with physics-guided LLM reasoning, achieving noise-robust few-shot radar HRRP target recognition ⚡.

---

> Noise-robust target recognition is essential for traffic monitoring and Intelligent Transportation Systems (ITS). Although High-Resolution Range Profile (HRRP) provides an efficient and all-weather representation of target scattering structures, conventional HRRP Automatic Target Recognition (ATR) remains vulnerable to noise and limited training data. While emerging Large Language Models (LLMs) offer promising training-free few-shot ATR capabilities, existing approaches relying on naive peak detection suffer from severe hallucinations and performance collapse under low Signal-to-Noise Ratio (SNR) conditions. To bridge this gap, we propose the Physics-Guided LLMs (PG-LLMs) framework, which integrates optimization-unfolded sparse reconstruction with the semantic reasoning of frozen LLMs. Specifically, we design a learnable Optimization-Unfolded Physical Tokenizer (OUPT) based on the unfolded Iterative Shrinkage-Thresholding Algorithm (ISTA) to replace unreliable raw text descriptions and recover precise scattering structures from noisy signals. Furthermore, a Physics-Informed Chain-of-Thought (Pi-CoT) mechanism is constructed to guide the LLM in performing reasoning adherent to electromagnetic physics. Experimental results demonstrate that our method outperforms state-of-the-art LLM-based baselines with a maximum accuracy gain of 22.83%, 22.00%, and 11.58% on the three evaluation datasets at 0 dB SNR, enabling the lightweight Qwen3-8B model to surpass the massive DeepSeekV3.2-671B baseline in severe noise conditions, providing a feasible path for enhancing vehicular perception in ITS.

![framework](assets/framework.png)

---

### Platform 💻

Developed and tested with Conda environment. Recommended OS: Linux (Ubuntu 20.04/22.04 LTS).

---

### Getting Started 🚀

```bash
git clone https://github.com/MountainChenCad/PG-LLMs.git
cd PG-LLMs
conda create -n pgllms python=3.8
conda activate pgllms
pip install -r requirements.txt
export API_KEY="your-api-key"   # OpenAI / Anthropic / Google / DeepSeek / ZhipuAI
```

---

### Dataset Structure 📁

Prepare the raw HRRP `.mat` files in the following structure:

```
dataset/
├── simulated/       # 12-class simulated aircraft, HRRP length 1000
├── measured/        # 12-class measured aircraft, HRRP length 500
└── car_measured/    # 3-class measured vehicles, HRRP length 128
```

---

### Usage 🧪

The full pipeline consists of four steps:

```bash
# 1. Preprocess: raw .mat -> .npy (train/test split, optional noise)
python pgllms/preprocess.py --datasets simulated measured car_measured --force

# 2. Train LISTA (or use pre-trained checkpoints)
python pgllms/training.py --dataset_key measured --epochs 100

# 3. Extract scattering centers (ista / lista / peak)
python pgllms/extract.py --dataset_key measured --method lista

# 4. Run PG-LLMs few-shot experiment
python pgllms/experiment.py \
  --model_name deepseek-chat --api_key "$API_KEY" \
  --api_provider deepseek_platform --dataset_key measured \
  --sc_method lista --cot_mode physics \
  --n_way 3 --k_shot_support 1 --num_fsl_tasks 50
```

Or simply run the example script:

```bash
bash run_example.sh
```

Key options: `--sc_method` {ista, lista, peak}, `--cot_mode` {physics, standard}, `--snr_db` for noisy evaluation, `--use_dynamic_neighbors` for DTW/KNN-based neighbor selection.

---

## 中文

**已被 IEEE Transactions on Vehicular Technology 2026 接收** 🎉🎉🎉

[[IEEE Xplore]](https://ieeexplore.ieee.org/document/11614478)

PG-LLMs 将优化展开的物理分词器与物理引导的 LLM 推理相结合，实现了噪声鲁棒的小样本雷达 HRRP 目标识别 ⚡。

---

> 噪声鲁棒性目标识别对于交通监测与智能交通系统（ITS）至关重要。高分辨距离像（HRRP）能够高效、全天候地表征目标的散射结构，但传统的 HRRP 自动目标识别（ATR）方法在噪声干扰和训练数据有限的条件下性能容易大幅下降。近年来兴起的大语言模型（LLMs）为免训练的小样本 ATR 提供了新的可能，然而现有方法依赖朴素的峰值检测，在低信噪比（SNR）条件下会产生严重幻觉，性能急剧崩溃。为弥合这一差距，本文提出物理引导大语言模型（PG-LLMs）框架，将优化展开的稀疏重建与冻结 LLM 的语义推理能力有机结合。具体而言，我们基于展开的迭代收缩阈值算法（ISTA）设计了可学习的优化展开物理分词器（OUPT），取代不可靠的原始文本描述，能够从含噪信号中精确恢复目标的散射结构；进一步地，构建物理信息思维链（Pi-CoT）机制，引导 LLM 进行符合电磁物理规律的推理。实验结果表明，在 0 dB SNR 条件下，本方法在三个评估数据集上分别取得最高 22.83%、22.00% 和 11.58% 的准确率提升，全面超越现有最先进的 LLM 基线，并使轻量级的 Qwen3-8B 模型在强噪声条件下反超参数量庞大的 DeepSeekV3.2-671B 基线，为提升智能交通系统中的车辆感知能力提供了一条可行路径。

![framework](assets/framework.png)

---

### 平台 💻

在 Conda 环境中开发和测试。推荐的操作系统：Linux（Ubuntu 20.04/22.04 LTS）。

---

### 快速开始 🚀

```bash
git clone https://github.com/MountainChenCad/PG-LLMs.git
cd PG-LLMs
conda create -n pgllms python=3.8
conda activate pgllms
pip install -r requirements.txt
export API_KEY="your-api-key"   # OpenAI / Anthropic / Google / DeepSeek / 智谱
```

---

### 数据集结构 📁

按以下结构准备原始 HRRP `.mat` 数据：

```
dataset/
├── simulated/       # 12 类仿真飞机，HRRP 长度 1000
├── measured/        # 12 类实测飞机，HRRP 长度 500
└── car_measured/    # 3 类实测车辆，HRRP 长度 128
```

---

### 使用方法 🧪

完整流程包含四个步骤：

```bash
# 1. 预处理：原始 .mat -> .npy（训练/测试划分，可选加噪）
python pgllms/preprocess.py --datasets simulated measured car_measured --force

# 2. 训练 LISTA（或使用预训练权重）
python pgllms/training.py --dataset_key measured --epochs 100

# 3. 提取散射中心（ista / lista / peak）
python pgllms/extract.py --dataset_key measured --method lista

# 4. 运行 PG-LLMs 小样本实验
python pgllms/experiment.py \
  --model_name deepseek-chat --api_key "$API_KEY" \
  --api_provider deepseek_platform --dataset_key measured \
  --sc_method lista --cot_mode physics \
  --n_way 3 --k_shot_support 1 --num_fsl_tasks 50
```

或直接运行示例脚本：

```bash
bash run_example.sh
```

主要选项：`--sc_method` {ista, lista, peak}，`--cot_mode` {physics, standard}，`--snr_db` 用于噪声评估，`--use_dynamic_neighbors` 启用基于 DTW/KNN 的动态邻居选择。

---

## Citation / 引用 📘

If PG-LLMs inspires your research, please cite:

如果 PG-LLMs 启发了您的研究，请引用：

```bibtex
@ARTICLE{11614478,
  author={Chen, Lingfeng and Niu, Xinyi and Hu, Panhe and Qiu, Xiangfeng and Zhang, Shuanghui and Liu, Zhen},
  journal={IEEE Transactions on Vehicular Technology},
  title={Optimization-Unfolded Physical Tokenizer for Noise-Robust Few-Shot Target Recognition via Physics-Guided LLMs},
  year={2026},
  volume={},
  number={},
  pages={1-13},
  keywords={Modeling;Large language models;Optimization;Indexes;Indexing;Target recognition;Distance measurement;Radar;Scattering;Aircraft;automatic target recognition (ATR);intelligent transportation systems (ITS);high-resolution range profile (HRRP);large language models (LLMs);few-shot learning (FSL);sparse reconstruction;physics-guided reasoning;noise robustness},
  doi={10.1109/TVT.2026.3715109}}
```

---

## License / 许可证 📜

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

本项目基于 MIT 许可证发布 - 详情请参见 [LICENSE](LICENSE) 文件。

---

## Contact / 联系方式 📧

**Lingfeng Chen**

🏢 National University of Defense Technology / 国防科技大学

📧 chenlingfeng@nudt.edu.cn

🌐 [Personal Homepage / 个人主页](https://github.com/MountainChenCad)
