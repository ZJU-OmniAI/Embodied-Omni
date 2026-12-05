<div align="center">

<img src="assets/omniai-logo.png" width="72" alt="ZJU-OmniAI">

# Embodied-Omni

**A series of open-source embodied-AI projects from [ZJU-OmniAI](https://github.com/ZJU-OmniAI) — models that *observe*, *reason*, and *act* in the physical world.**

Long-horizon task planning · environment-state reasoning · self-reflection · real-robot deployment

<a href="https://github.com/ZJU-OmniAI/Embodied-Omni/stargazers"><img alt="Stars" src="https://img.shields.io/github/stars/ZJU-OmniAI/Embodied-Omni?style=flat&logo=github&color=181717"></a>
<a href="https://github.com/ZJU-OmniAI/Embodied-Omni/forks"><img alt="Forks" src="https://img.shields.io/github/forks/ZJU-OmniAI/Embodied-Omni?style=flat&logo=github&color=555555"></a>
<a href="./LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Mulan_PSL_v2-yellow"></a>
<a href="https://arxiv.org/abs/2503.21696"><img alt="arXiv" src="https://img.shields.io/badge/Paper-arXiv-B31B1B?logo=arxiv&logoColor=B31B1B"></a>
<a href="https://aclanthology.org/2026.acl-long.1910/"><img alt="ACL 2026" src="https://img.shields.io/badge/ACL_2026-Main-EE3F24"></a>
<a href="./embodied_memory/"><img alt="AAAI 2027" src="https://img.shields.io/badge/AAAI_2027-EmbodiedMemory--Bench-1F4E9D"></a>
<a href="https://huggingface.co/datasets/zwq2018/embodied_reasoner"><img alt="Hugging Face" src="https://img.shields.io/badge/Data_and_Models-Hugging_Face-FFD21E?logo=huggingface&amp;logoColor=FFD21E"></a>
[![Papers with Code: SOTA on RxR-CE](https://paperswithcode.co/api/v1/papers/2608.17512/leaderboard-badge.svg?eval=40727&live=1)](https://paperswithcode.co/api/v1/papers/2608.17512/leaderboard-badge-link?eval=40727)

**[Embodied-Reasoner](#-embodied-reasoner) · [Embodied-Navigator](#-embodied-navigator) · [EmbodiedMemory-Bench](#-embodiedmemory-bench) · [Quick start](#-quick-start) · [Citation](#-citation)**

</div>

> [!NOTE]
> **This repository was renamed.** It was previously `zwq2018/embodied_reasoner` — the URL cited in the Embodied-Reasoner paper — and is now `ZJU-OmniAI/Embodied-Omni`, hosting the whole Embodied-Omni series. GitHub redirects the old URL here automatically, so existing links, clones, and remotes keep working.
> **Looking for Embodied-Reasoner? It now lives in [`embodied_reasoner/`](./embodied_reasoner/).**

---

<!-- hf-downloads:start -->

## Hugging Face downloads

Automatically updated all-time counts from Hugging Face. Cross-repository totals are refreshed every 5 minutes. Badges are cached and may lag behind the source. [Refresh details](https://github.com/ZJU-OmniAI/.github/tree/main/metrics).

| Project | Resource | Type | All-time downloads |
| :--- | :--- | :--- | ---: |
| [Embodied-Reasoner](./embodied_reasoner/) | [embodied_reasoner](https://huggingface.co/datasets/zwq2018/embodied_reasoner) | Dataset | [![downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fdatasets%2Fzwq2018%2Fembodied_reasoner%3Fexpand%255B%255D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=downloads&color=FFD21E&logo=huggingface&cacheSeconds=300)](https://huggingface.co/datasets/zwq2018/embodied_reasoner) |
| [Embodied-Navigator](./embodied_navigator/) | [Embodied-Navigator-7B-GRPO](https://huggingface.co/UnderTides/Embodied-Navigator-7B-GRPO) | Model | [![downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FUnderTides%2FEmbodied-Navigator-7B-GRPO%3Fexpand%255B%255D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=downloads&color=FFD21E&logo=huggingface&cacheSeconds=300)](https://huggingface.co/UnderTides/Embodied-Navigator-7B-GRPO) |
| [EmbodiedMemory-Bench](./embodied_memory/) | [EmbodiedMemoryBench](https://huggingface.co/datasets/lzLiang/EmbodiedMemoryBench) | Dataset | [![downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fdatasets%2FlzLiang%2FEmbodiedMemoryBench%3Fexpand%255B%255D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=downloads&color=FFD21E&logo=huggingface&cacheSeconds=300)](https://huggingface.co/datasets/lzLiang/EmbodiedMemoryBench) |

[![models downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2FZJU-OmniAI%2F.github%2Fhf-download-stats%2Fdownloads.json&query=%24.groups%5B%22embodied-omni%22%5D.models&label=models+downloads&color=FFD21E&logo=huggingface&cacheSeconds=300)](https://raw.githubusercontent.com/ZJU-OmniAI/.github/hf-download-stats/downloads.json) [![datasets downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2FZJU-OmniAI%2F.github%2Fhf-download-stats%2Fdownloads.json&query=%24.groups%5B%22embodied-omni%22%5D.datasets&label=datasets+downloads&color=FFD21E&logo=huggingface&cacheSeconds=300)](https://raw.githubusercontent.com/ZJU-OmniAI/.github/hf-download-stats/downloads.json) [![total downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2FZJU-OmniAI%2F.github%2Fhf-download-stats%2Fdownloads.json&query=%24.groups%5B%22embodied-omni%22%5D.total&label=total+downloads&color=FFD21E&logo=huggingface&cacheSeconds=300)](https://raw.githubusercontent.com/ZJU-OmniAI/.github/hf-download-stats/downloads.json)

<!-- hf-downloads:end -->

## 🌏 Overview

Embodied intelligence needs more than a strong VLM: an agent has to *keep interacting* with the world, *remember* what it has already seen, *reason* about where things are, and *correct itself* when a plan fails. **Embodied-Omni** collects our work on exactly this loop, and releases it end to end — data engines, training recipes, evaluation harnesses, and real-robot deployment code.

Three projects live here today, covering complementary parts of physical-world competence:

| Project | One-line summary | Embodiment & benchmark | Status |
|---|---|---|---|
| 🔍 **[Embodied-Reasoner](./embodied_reasoner/)** | An **embodied reasoning model** for the physical world: it plans long-horizon tasks, reasons about the state of its environment, and reflects on its own actions while it keeps interacting. | Indoor agent in AI2-THOR (107 scenes) | **ACL 2026 Main** ✅ |
| 🧭 **[Embodied-Navigator](./embodied_navigator/)** | A vision-language **navigation** framework: the VLM points at a pixel instead of regressing coordinates, thinks only at critical nodes, compresses history into anchors, and is aligned with Two-Level GRPO. | Habitat R2R-CE / RxR-CE + Unitree Go2 quadruped | <a href="https://arxiv.org/abs/2608.17512"><img alt="arXiv" src="https://img.shields.io/badge/Paper-arXiv-B31B1B?logo=arxiv&logoColor=B31B1B"></a> |
| 🧠 **[EmbodiedMemory-Bench](./embodied_memory/)** | A benchmark for **embodied memory**: agents must retain observations, update world state, learn from interaction outcomes, and transfer experience across later tasks. | AI2-THOR & ProcTHOR · 2,554 episodes | **AAAI 2027** ✅ <a href="https://arxiv.org/abs/2609.28236"><img alt="arXiv 2609.28236" src="https://img.shields.io/badge/Paper-arXiv-B31B1B?logo=arxiv&logoColor=B31B1B"></a> |

Common design principles across the series:

- **🧠 Reason where it matters** — explicit thinking (analysis, spatial reasoning, reflection, planning, verification) instead of blind action prediction.
- **🖼️ Interleaved multimodal context** — long observation–thought–action trajectories rather than single-image QA.
- **🔁 Iterative alignment** — imitation learning first, then self-exploration / reinforcement learning against environment feedback.
- **📦 Fully open** — synthesis engines, datasets, training scripts, evaluation code, and deployment services, not just weights.

---

## 🔍 Embodied-Reasoner

<div align="center">

**Synergizing Visual Search, Reasoning, and Action for Embodied Interactive Tasks**

*ACL 2026 Main Conference*

[📄 Paper](https://aclanthology.org/2026.acl-long.1910/) · [📑 arXiv](https://arxiv.org/abs/2503.21696) · [🌐 Project page](https://embodied-reasoner.github.io) · [🤗 Dataset](https://huggingface.co/datasets/zwq2018/embodied_reasoner) · [📺 Talk (Bilibili)](https://www.bilibili.com/video/BV1Cs7Hz4ETk?t=1623.2) · [📂 Code](./embodied_reasoner/)

</div>

### 🎬 Demo

https://github.com/user-attachments/assets/da9c5b42-ab8e-4101-9ec0-a226590d23fc

<p align="center"><em>Embodied-Reasoner explores a room, reflects on what it has already checked, and finds hidden objects to complete a long-horizon instruction.</em></p>

### What it does

Embodied-Reasoner is an embodied reasoning model: given an instruction such as *"Locate the apple and put it in the microwave"*, it sees only ego-centric images and alternates between **thinking** and **acting** for dozens of turns until the physical goal is reached.

- **👉 Long-horizon task planning** — decomposes an instruction into a sequence of navigation and manipulation steps, and keeps that plan coherent across a whole episode.
- **👉 Environment-state reasoning** — tracks where it has been, what each container holds, and where a still-unseen object is most likely to be, from a long interleaved image–text history.
- **👉 Reflection on its own behaviour** — notices details it missed, rules out places it has already checked, and revises the plan instead of repeating a failed search.
- **👉 Interactive exploration** — autonomously observes, navigates, opens containers, and manipulates or transports objects that are not visible at the start.
- **👉 Task and Trajectory Engine** — automatically synthesizes coherent *Observation–Thought–Action* trajectories over 107 indoor scenes, 2,100 interactive objects, and 2,600 containers.
- **👉 Open data** — [9.3k trajectories, 64k first-person images, and 8M thought tokens](https://huggingface.co/datasets/zwq2018/embodied_reasoner) on Hugging Face.

Training is a three-stage recipe — **imitation learning → self-exploration tuning → self-correction (reflection) tuning** — producing the Embodied-Interactor / Explorer / Reasoner checkpoints in 7B and 2B sizes.

➡️ **[Full README, benchmarks, training, evaluation, and data engine →](./embodied_reasoner/)**

---

## 🧭 Embodied-Navigator

<div align="center">

**Point, Think, Memorize, and Align for Efficient Embodied Navigation**

*"Point in pixels. Move in 3D. Think when needed. Remember what matters."*

[🌐 Project page](https://zju-omniai.github.io/Embodied-Navigator/) · [🤗 Model](https://huggingface.co/UnderTides/Embodied-Navigator-7B-GRPO) · [📂 Code](./embodied_navigator/) · [🔗 Standalone repo](https://github.com/ZJU-OmniAI/Embodied-Navigator)

</div>

### 🎬 Demo

https://github.com/user-attachments/assets/695b83b4-7672-4d77-ac5b-dc455258e036

<p align="center"><em>Method overview and zero-shot deployment on a Unitree Go2 quadruped.</em></p>

### What it does

Instead of asking a VLM to regress 3D coordinates or emit long strings of atomic actions, Embodied-Navigator lets it act as a **visual pointer**: pick one of four RGB views, point at a pixel, and let a SLAM controller execute the projected 3D waypoint.

<p align="center">
  <img src="embodied_navigator/docs/img/architecture.png" width="92%" alt="Embodied-Navigator architecture">
</p>

| Component | Mechanism | Effect |
|---|---|---|
| **Point** | Predict a 2D pixel waypoint, then project it to 3D through depth | Reuses the VLM's pretrained visual grounding; leaves metric geometry to deterministic modules |
| **Think** | Trigger chain-of-thought only at critical topological nodes | Concentrates computation on crossroads, doorways, and target-relevant decisions |
| **Memorize** | Anchor-Trajectory Memory: keep critical states as anchors, compress the rest into Space-Time Indicators | Preserves long-horizon topology without storing every frame |
| **Align** | Two-Level GRPO combining local action and global trajectory advantages | Closes the credit-assignment gap between final success and individual decisions |

The policy is trained on R2R-CE and RxR-CE in Habitat and deployed zero-shot on a Unitree Go2 quadruped — no robot-specific fine-tuning.

### 📺 Real-world deployment videos

Six representative zero-shot trials, drawn from the 100-episode real-world evaluation (click to play on GitHub, or watch them inline on the [project page](https://zju-omniai.github.io/Embodied-Navigator/)):

| Scene | Video | Notes |
|---|---|---|
| Cross-scenario | [cross-scenario.mp4](./embodied_navigator/docs/img/cross-scenario.mp4) | Long-horizon episode with an indoor→outdoor transition |
| Indoor hall | [hall.mp4](./embodied_navigator/docs/img/hall.mp4) | Long-corridor navigation with sparse reasoning |
| Meeting room | [meeting-room.mp4](./embodied_navigator/docs/img/meeting-room.mp4) | Cluttered indoor navigation |
| Outdoors | [outdoors.mp4](./embodied_navigator/docs/img/outdoors.mp4) | Open outdoor scene |
| Laboratory test area | [playground.mp4](./embodied_navigator/docs/img/playground.mp4) | Indoor lab navigation |
| Outdoors (**failure case**) | [outdoors-failed.mp4](./embodied_navigator/docs/img/outdoors-failed.mp4) | Target leaves all camera views; the policy stops prematurely |

➡️ **[Full README, benchmarks, training, evaluation, and robot serving →](./embodied_navigator/)**

---

## 🧠 EmbodiedMemory-Bench

<div align="center">

**Benchmarking Embodied Memory for Long-Horizon Embodied Tasks**

*AAAI 2027*

[📄 Paper](https://arxiv.org/abs/2609.28236) · [🌐 Project page](https://zju-omniai.github.io/Embodied-Omni/EmbodiedMemoryBench/) · [🤗 Dataset](https://huggingface.co/datasets/lzLiang/EmbodiedMemoryBench) · [📂 Code](./embodied_memory/)

</div>

### 🎬 Demo

https://github.com/user-attachments/assets/13a1025d-c691-4b15-892d-ecc5544418c4

<p align="center"><em>EmbodiedMemory-Bench evaluates whether an agent can retain, update, and use embodied memory across long-horizon interactive tasks.</em></p>

<p align="center">
  <img src="embodied_memory/assets/task-overview.png" width="92%" alt="EmbodiedMemory-Bench task overview">
</p>

EmbodiedMemory-Bench evaluates whether an agent can build, maintain, and use memory while interacting with a changing environment. It contains **2,554 executable episodes** across four challenges: passive observation, dynamic tracking, interaction-derived state, and experience generalization.

The release includes a simulator-grounded construction pipeline, a transparent Embodied-Memorizer baseline, and an evaluation runner. The complete benchmark data is available on Hugging Face, while this repository contains the public implementation and reproducible interfaces.

➡️ **[Full README, benchmark format, memory system, evaluation, and data access →](./embodied_memory/)**

## 📂 Repository layout

Each project is self-contained in its own top-level directory, with its own README, requirements, and scripts.

```text
Embodied-Omni/
├── embodied_reasoner/        # ACL 2026 · interactive embodied reasoning
│   ├── data_engine/          # Task & O1-style trajectory synthesis (AI2-THOR)
│   ├── data/                 # Dataset format and samples
│   ├── finetune/             # Three-stage training configs
│   ├── evaluate/             # 809-case interactive evaluation framework
│   ├── inference/            # Model inference
│   └── scripts/              # train.sh / eval.sh
├── embodied_navigator/       # Vision-language navigation
│   ├── src/agent/            # Policy, selective reasoning, Anchor-Trajectory Memory
│   ├── src/model/            # Navigation-adapted Qwen2.5-VL
│   ├── src/train/            # SFT + Two-Level GRPO
│   ├── src/env/ src/eval/    # Continuous-navigation env, NE/OS/SR/SPL/nDTW metrics
│   ├── src/server/           # FastAPI + ROS2 service for the Unitree Go2
│   ├── config/ scripts/      # Experiment configs and launch scripts
│   └── docs/                 # Project homepage, figures, deployment videos
├── embodied_memory/          # AAAI 2027 · embodied memory benchmark and memory system
│   ├── src/                  # EMem-Bench and Embodied-Memorizer packages
│   ├── assets/               # Paper and project figures
│   └── pyproject.toml        # Package and optional dependencies
└── assets/                   # Shared repository assets
```

## ⚡ Quick start

```shell
git clone https://github.com/ZJU-OmniAI/Embodied-Omni.git
cd Embodied-Omni

# Interactive embodied reasoning (AI2-THOR)
cd embodied_reasoner && cat README.md

# Vision-language navigation (Habitat / real robot)
cd ../embodied_navigator && cat README.md

# Embodied memory benchmark (AI2-THOR / ProcTHOR)
cd ../embodied_memory && cat README.md
```

Each project ships its own environment setup; do not mix them in one conda environment. Paths inside a project README are relative to that project directory.

## 📰 News

- **2026.11** — EmbodiedMemory-Bench accepted to **AAAI 2027**.
- **2026.09** — EmbodiedMemory-Bench joins the repository with 2,554 episodes, the Embodied-Memorizer baseline, and its public evaluation code.
- **2026.08** — Embodied-Navigator joins the repository; `zwq2018/embodied_reasoner` becomes **`ZJU-OmniAI/Embodied-Omni`**, the home of the whole series.
- **2026.04** — Embodied-Reasoner accepted to **ACL 2026 Main Conference**.
- **2026.01** — [Invited talk @ 视觉语言导航](https://www.bilibili.com/video/BV149cjz5Es5/).
- **2025.05** — [Invited talk @ 智猩猩](https://www.bilibili.com/video/BV1Cs7Hz4ETk).
- **2025.03** — Embodied-Reasoner paper and dataset released.

## Media Coverage · 媒体报道

- **EmbodiedMemory-Bench · 新智元 · 2026.10** — [具身智能体长程记忆：看见不等于记住，浙大提出具身记忆基准](https://mp.weixin.qq.com/s?__biz=MzI3MTA0MTk1MA==&mid=2652735627&idx=3&sn=2195898b4588173b111e6ffc13732156)
- **Embodied-Navigator · 新智英 · 2026.08** — [浙大&浙江人形提出高效具身导航模型，统一动作、思考、记忆与强化学习！](https://mp.weixin.qq.com/s?__biz=MzE5MTA0NzYxMQ==&mid=2247517546&idx=1&sn=36f6f48ef7b205cf90921a6a0326cc68&chksm=97edfe09f63dfb5ccf46fd2d1e053538b6eadff657e2bc32af7dc1723ccae29ccc05cb0620eb#rd)

## 📚 Citation

If you find this series useful, please cite the corresponding paper.

<details open>
<summary><b>Embodied-Reasoner</b> (ACL 2026)</summary>

```bibtex
@inproceedings{zhang-etal-2026-embodied,
    title = "Embodied-Reasoner: Synergizing Visual Search, Reasoning, and Action for Embodied Interactive Tasks",
    author = "Zhang, Wenqi  and
      Wang, Mengna  and
      Liu, Gangao  and
      Xu, Huixin  and
      Jiang, Yiwei  and
      Shen, Yongliang  and
      Hou, Guiyang  and
      Zheng, Zhe  and
      Zhang, Hang  and
      Li, Xin  and
      Liu, Jiajun  and
      Lu, Weiming  and
      Li, Peng  and
      Zhuang, Yueting",
    booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.1910/",
    doi = "10.18653/v1/2026.acl-long.1910",
    pages = "41178--41207",
    ISBN = "979-8-89176-390-6"
}
```

</details>

<details>
<summary><b>Embodied-Navigator</b></summary>

```bibtex
@misc{feng2026embodiednavigator,
  title     = {Embodied-Navigator: Point, Think, Memorize, and Align
               for Efficient Embodied Navigation},
  author    = {Feng, Hongyan and Chen, Sunlai and Liu, Xuanyu and Pan, Miao and
               Xie, Yangfan and Cui, Yuxiang and Zhou, Zhongxiang and
               Xiong, Rong and Zhang, Wenqi and Yin, Jianwei and
               Zhuang, Yueting and Zhang, Xuhong},
  year      = {2026},
  eprint    = {2608.17512},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url       = {https://arxiv.org/abs/2608.17512}
}
```

</details>

<details>
<summary><b>EmbodiedMemory-Bench</b> (AAAI 2027)</summary>

```bibtex
@inproceedings{embodiedmemorybench,
  title         = {EmbodiedMemory-Bench: Benchmarking Embodied Memory for Long-Horizon Embodied Tasks},
  author        = {Liang, Lizhou and Zhong, Xinyu and Pan, Miao and Zhou, Xiaohe and Liu, Xuanyu and Li, Qinfeng and Li, Peng and Chen, Jintao and Zhang, Xuhong and Zhang, Wenqi},
  booktitle     = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year          = {2027},
  eprint        = {2609.28236},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2609.28236}
}
```

</details>

## 🙏 Acknowledgements

Embodied-Reasoner builds on [AI2-THOR](https://github.com/allenai/ai2thor) for simulation and [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) for training. Embodied-Navigator builds on [Habitat-Lab](https://github.com/facebookresearch/habitat-lab) and [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL). EmbodiedMemory-Bench builds on [AI2-THOR](https://github.com/allenai/ai2thor) and [ProcTHOR](https://github.com/allenai/procthor) for simulator-grounded benchmark construction. Thanks to all of these projects.

## 📬 Contact

Questions, issues, and collaborations are welcome — open an [issue](https://github.com/ZJU-OmniAI/Embodied-Omni/issues) or email us:

- Embodied-Reasoner — zhangwenqi@zju.edu.cn · lipeng@iscas.ac.cn
- Embodied-Navigator — hongyanfeng@zju.edu.cn · zhangxuhong@zju.edu.cn

## 📄 License

Released under the [Mulan PSL v2](./LICENSE) license.

---

<div align="center">

⭐ **If this work helps your research, please consider starring the repository.**

</div>
