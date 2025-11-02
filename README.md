*“Fake News Detection and Analysis on BuzzFeed Dataset Using Machine Learning”*

---

# Fake News Detection and Analysis on BuzzFeed Dataset Using Machine Learning

### Project Overview
This project explores **fake news detection and content analysis** on the **BuzzFeed dataset** using **Natural Language Processing (NLP)** and **Machine Learning (ML)** techniques.  
It combines **Exploratory Data Analysis (EDA)** and **supervised classification** to identify the most effective model and preprocessing strategy for distinguishing between *real* and *fake* news.

---

## Table of Contents
- [Objective](#-objective)
- [Dataset](#-dataset)
- [Data Preprocessing](#-data-preprocessing)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Modeling](#-modeling)
- [Results](#-results)
- [Visualization Samples](#-visualization-samples)
- [How to Run](#-how-to-run)
- [Tech Stack](#-tech-stack)
- [Future Work](#-future-work)
- [Research Paper](#-research-paper)

---

## Objective
To **analyze, visualize, and classify** BuzzFeed news articles using NLP pipelines and multiple ML models, comparing performance:
- With vs. Without Text Preprocessing  
- Across three input types:
  - **Text**
  - **Title**
  - **Text + Title**

---

## Dataset
The project uses a subset of the **BuzzFeed dataset** (from the [FakeNewsNet repository](https://github.com/KaiDMML/FakeNewsNet)) containing:
- News **titles**
- **Full article text**
- Source information
- Label: `Fake` or `Real`

---

## Data Preprocessing
Applied standard NLP cleaning and normalization:
- Lowercasing and punctuation removal  
- Tokenization using NLTK  
- Stopword removal  
- Porter stemming  
- Feature extraction via **CountVectorizer**  
- Conversion into Bag-of-Words matrix  

```python
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [stemmer.stem(t) for t in tokens if t not in stopwords]
    return " ".join(tokens)
````

---

## 📊 Exploratory Data Analysis

Key findings:

* Visualized **top sources** of real vs. fake news
* Analyzed **word frequency** in titles and text
* Compared **title length distributions**
* Discovered linguistic and structural differences between fake and real news

**Example Visualizations:**

| Figure                      | Description                                         |
| :-------------------------- | :-------------------------------------------------- |
| `Sources of Real News`      | Distribution of credible vs. questionable outlets   |
| `Word Frequency in Titles`  | Frequent tokens used in real vs fake headlines      |
| `Title Length Distribution` | Fake news tends to use shorter, emotional headlines |

---

## 🤖 Modeling

Three machine learning algorithms were evaluated on preprocessed and raw text:

| Model                  | Description                                                        |
| :--------------------- | :----------------------------------------------------------------- |
| **Random Forest**      | Ensemble-based classifier offering robustness and interpretability |
| **Naive Bayes**        | Probabilistic baseline leveraging token occurrence likelihoods     |
| **Passive Aggressive** | Online linear model effective for sparse text data                 |

All models were trained using **CountVectorizer** features with 80:20 train-test split.

---

## 🧠 Results

Final performance (Accuracy %):

| Feature Type     | Random Forest (w/) | Random Forest (w/o) | Naive Bayes (w/) | Naive Bayes (w/o) | Passive Aggressive (w/) | Passive Aggressive (w/o) |
| :--------------- | :----------------: | :-----------------: | :--------------: | :---------------: | :---------------------: | :----------------------: |
| **Text**         |       **87**       |          76         |        69        |         67        |            80           |            85            |
| **Title**        |         64         |          62         |        60        |         58        |            60           |            55            |
| **Text + Title** |         76         |          78         |        65        |         64        |            75           |          **89**          |

✅ **Best Result:**
**Passive Aggressive (without preprocessing)** on combined **Text + Title** → **89% accuracy**
**Random Forest (with preprocessing)** on Text → **87% accuracy**

---

## 🖼️ Visualization Samples

Below are some outputs from the analysis:

|         Sources of Real News        |         Sources of Fake News        |
| :---------------------------------: | :---------------------------------: |
| ![Real](notebook_image_cell_48.png) | ![Fake](notebook_image_cell_52.png) |

|         Word Frequency (Titles)        |         Word Frequency (Texts)        |
| :------------------------------------: | :-----------------------------------: |
| ![Titles](notebook_image_cell_101.png) | ![Texts](notebook_image_cell_129.png) |

|        Title Length Distribution       |
| :------------------------------------: |
| ![Length](notebook_image_cell_134.png) |

---

## ⚙️ How to Run

### 🧩 Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk
```

### 🚀 Run the Notebook

```bash
jupyter notebook BuzzFeed_News_Analysis_and_Classification.ipynb
```

### 🧪 Optional: Export Paper

You can find the full IEEE-style research paper in:

```
BuzzFeed_Full_Paper.tex
```

Compile on [Overleaf](https://www.overleaf.com/) for PDF output.

---

## 🧰 Tech Stack

* **Language:** Python
* **Libraries:** `pandas`, `numpy`, `nltk`, `matplotlib`, `seaborn`, `scikit-learn`
* **Models:** Random Forest, Naive Bayes, Passive Aggressive
* **Tools:** Jupyter Notebook, Overleaf (LaTeX IEEE Paper)

---

## 🔮 Future Work

* Incorporate **BERT / RoBERTa** for contextual embeddings
* Use **TF-IDF** or **Word2Vec** for richer semantics
* Include **metadata** (source credibility, authorship, temporal cues)
* Develop a **real-time fake news detection web app**

---

## 📄 Research Paper

The IEEE-format research paper is included:

> 📝 **Fake News Detection and Analysis on BuzzFeed Dataset Using Machine Learning**
> 📂 File: [`BuzzFeed_Full_Paper.tex`](BuzzFeed_Full_Paper.tex)

---
