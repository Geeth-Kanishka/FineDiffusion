# FineDiffusion

**FineDiffusion** is a full-stack, research-backed project that enhances text-to-image diffusion models with both **subject personalization** and **conditional control**. Built using React, Flask, PyTorch, and Hugging Face libraries, the system allows users to generate highly customized images using personalized subjects and conditioning images such as canny edges.

---

## 🚀 Features

* ✅ **Subject Personalization** (e.g., generate "a photo of *your dog*" in various styles)
* ✅ **Conditional Control** using ControlNet and canny edge images
* ✅ **Unified Inference Pipeline** for combining both personalization and conditioning
* ✅ **Fine-tuning with custom datasets**
* ✅ **Modern UI** built with React, Tailwind CSS, and Flowbite
* ✅ **Backend API** using Flask with Hugging Face inference endpoint integration
* ✅ **Support for multi-GPU training** via Hugging Face Accelerate and Kaggle

---

## 🧠 Project Highlights

* 🔬 Fine-tunes **Stable Diffusion** with LoRA adapters
* 🐾 Uses custom few-shot datasets for personalized subject training
* 🖼️ Converts LAION aesthetics images into conditioning pairs with OpenCV
* 📈 Achieved a **CLIP Score of 71.15** for the final model
* 🧪 All training pipelines are tested in **Kaggle** and **Google Colab**
* ☁️ Model hosted using **Hugging Face inference endpoints**

---

## 💠 Tech Stack

| Layer          | Tools / Libraries                              |
| -------------- | ---------------------------------------------- |
| Frontend       | React, TailwindCSS, Flowbite, Redux            |
| Backend        | Flask (Python), OpenCV, Hugging Face API       |
| Model Training | PyTorch, Diffusers, ControlNet, LoRA, Xformers |
| Data Handling  | img2dataset, NumPy, Accelerate, JSONL format   |
| IDEs           | Kaggle, Google Colab, VSCode, Jupyter          |

---

## ⚙️ Getting Started

### 1. Clone the Repo

```bash
git clone https://github.com/Geeth-Kanishka/FineDiffusion.git
cd FineDiffusion
```

### 2. Setup Backend

```bash
cd backend
pip install -r requirements.txt
python app.py
```

### 3. Setup Frontend

```bash
cd frontend
npm install
npm start
```

---
`w1830175` | `20200508`
🔗 [GitHub](https://github.com/Geeth-Kanishka)
