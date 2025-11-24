<div align="center">

# 🧠 Crowd Behavior Analysis
### Aerial Video Crowd-Behavior Classification with a CNN-LSTM Hybrid Network

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN--LSTM-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Frame%20Extraction-5C3EE8?logo=opencv&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/status-academic%20project-yellow)
[![🤗 Live Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Live%20Demo-yellow)](https://huggingface.co/spaces/usman-khn/Crowd-Behavior-Detection)

A PyTorch notebook that processes drone/aerial video clips and classifies crowd behavior into four categories — **aggressive, idle, normal, panic** — using a CNN encoder for spatial features and an LSTM for temporal reasoning across frames.

**🚀 [Try the live demo on Hugging Face Spaces →](https://huggingface.co/spaces/usman-khn/Crowd-Behavior-Detection)**

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Live Demo](#-live-demo)
- [How It Works](#-how-it-works)
- [Model Architecture](#-model-architecture)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Dataset Format](#-dataset-format)
- [Related Work & Datasets](#-related-work--datasets)
- [Known Issues](#-known-issues)
- [Team](#-team)

---

## 🔍 Overview

This project was built as an ANN/deep-learning coursework project (NUST MCS, Semester 6). It takes short aerial video clips of crowds, breaks each clip into 16-frame sequences, and feeds them through a **CNN → LSTM → Fully Connected** pipeline to predict one of four crowd-behavior classes:

| Class | Label |
|:---:|---|
| 🟠 | Aggressive |
| ⚪ | Idle |
| 🟢 | Normal |
| 🔴 | Panic |

Everything — data loading, model definition, training, evaluation and ad-hoc inference — lives in a single notebook: [`Crowd_Behavior_Analysis_CNN_LSTM.ipynb`](Crowd_Behavior_Analysis_CNN_LSTM.ipynb).

---