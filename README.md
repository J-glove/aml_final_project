# 🧬 PHG-Net: Persistent Homology Guided Medical Image Classification ⭐💯🔥

> _Advanced Machine Learning Final Project_ 🎓 — Literally just some wild topological deep learning for medical imaging go brrrr 🏥🚀

## 🌟 Overview (aka what even is this??)

Yo so basically we threw **PHG-Net** 🚀 together — this neural network is absolutely WILD 🤪. It takes **persistent homology** (fancy topology math vibes) 📐 mixed with **deep learning** 🧠 and goes HARD on medical image classification. Like seriously, it's grabbing spatial features AND topological stuff, which makes it way cooler than boring old CNNs. No cap! 💪✨

**The Secret Sauce 🍝:** 🎨🔥

- 🏗️ **ResNet50 Backbone** — It's THICC and pulls out features like a boss ✨💪
- 🔺 **PointNet Encoder** — Vibes with persistence diagrams fr fr 🎯😩
- 📊 **Persistent Homology** — Pre-computed topology goodness via Gudhi (whatever that means lol) 🧮🤷

📄 **Original Paper:** 📚 [Check out the big brain stuff here lmao](https://openaccess.thecvf.com/content/WACV2024/papers/Peng_PHG-Net_Persistent_Homology_Guided_Medical_Image_Classification_WACV_2024_paper.pdf) (WACV 2024) 🏆🎉

## 📂 The Files (organized chaos) 🗂️🎪

| What                 | Why Tho 🤔                                             |
| -------------------- | ------------------------------------------------------ |
| `main.py`            | 🎯 like... trains stuff?? orchestration vibes 🔄💀     |
| `model.py`           | 🧠 THE BIG BOY — the actual PHG-Net lives here fr 🏛️🚀 |
| `encoder.py`         | 🔺 point cloud go brrr (persistence diagrams ftw) ⚙️✨ |
| `dataset.py`         | 📦 slaps the data around until it looks nice 🔀💥      |
| `gen_pd.py`          | 📊 makes those fancy diagrams (gudhi is wild) 🔧🤪     |
| `create_pd_graph.py` | 📈 pretty pictures go WOOSH 🖼️🎨                       |
| `requirements.txt`   | 📋 literally just pip install this lol 📚😅            |

## 🚀 How to Actually Use This Thing ⚡😂

okay okay okay so listen:

```bash
# Step 1: grab the stuff we need 💾
pip install -r requirements.txt

# Step 2: make the topology charts (idk man) 🧮✨
python gen_pd.py

# Step 3: TRAIN 🔥🔥🔥 (this is where the magic happens)
python main.py
```

and then... profit?? 📈💰

## 🤷 Why Should You Even Care?? 🤔💭

okay so like imagine you're looking at medical images right?? 🏥 but you're NOT just looking at pixels like some casual™️ CNN 😴. nah nah nah, you're ALSO looking at the SHAPES and the TOPOLOGY of those images 🔺. it's like... you're getting the whole vibe check, you know??

plus topological features are literally INVARIANT to a bunch of transformations which is lowkey insane??? like the neural network just GETS IT 🧠✨. no need to worry about rotation or scaling nonsense — this bad boy just absorbs the topological essence™️ 🌀

## 😅 Dependencies (aka stuff you gotta yeet into your environment)

- PyTorch 🔥 (because obviously)
- Gudhi 🧮 (for the topology charts that confuse everyone)
- NumPy 🎢 (the OG)
- scikit-learn 🤖 (because data science go brrr)
- PIL/Pillow 🖼️ (for the images duh)

## 🎓 Paper Stuff (if you wanna get REAL nerdy)

The OG paper dropped at WACV 2024 and honestly it SLAPS 🔥. It's by Peng et al. and it's all about combining persistent homology with neural networks for medical imaging. If you actually read the whole paper you're a legend tbh. Most of us just yoinked the architecture and called it a day lmaoooo 😂

[Read it here if you're feeling spicy 📚](https://openaccess.thecvf.com/content/WACV2024/papers/Peng_PHG-Net_Persistent_Homology_Guided_Medical_Image_Classification_WACV_2024_paper.pdf)

## 🧪 What This Actually Does™️

1️⃣ **Load some medical images** — could be anything honestly, xrays, ct scans, whatever 🩻
2️⃣ **Compute persistence diagrams** — fancy topological summaries of the image (Gudhi handles this like a champ) 📊
3️⃣ **Feed 'em to the model** — ResNet50 gets the image, PointNet gets the diagrams 🧠
4️⃣ **???** 🤷
5️⃣ **PROFIT** 💰📈

## 🚨 Fair Warning ⚠️

- this code WILL absolutely murder your GPU (RIP) 💀
- training takes FOREVER ⏳😴
- no one really knows why persistent homology helps tbh, it just do 🤪
- if it doesn't work just add more layers lol (jk... unless??) 🤔
- good luck debugging this absolute UNIT of a model 🛠️😭

## 🎉 Cool Stuff We Did

- ✨ implemented the whole PHG-Net thing from scratch (mostly)
- 🔺 got persistence diagrams working with Gudhi (pain and suffering)
- 🧠 combined ResNet50 + PointNet in a way that probably violates some law of physics
- 📊 made pretty visualizations (sometimes they work??)
- 😂 wrote this README while losing our minds

## 📞 Questions? Issues? Vibes Check?

honestly just yolo it and see what happens 🤷‍♂️✨
