# 📧 Email Spam Detection

> A beginner-friendly Natural Language Processing (NLP) project that detects spam messages using Python, NLTK, and scikit-learn.

---

## 📌 What Does This Project Do?

This project teaches you how to **automatically detect spam messages** using machine learning and text analysis. Given an SMS or email message, the model predicts:

- **Ham (0)** → Legitimate message
- **Spam (1)** → Unwanted/spam message

You'll learn how to:

- Work with **raw text data** (not numbers!)
- Clean and preprocess text using **NLP techniques**
- Convert words into numbers using **TF-IDF**
- Visualise spam patterns with **word clouds** and **frequency charts**
- Train **3 classification models** and compare them
- Understand the **Precision vs Recall trade-off** for spam filters

This is an **NLP (Natural Language Processing)** project — a completely different type of ML from predicting numbers or classifying flowers!

---

## 🧠 Machine Learning Models Used

| Model | What It Does |
|---|---|
| **Naive Bayes** | A probabilistic model that works by calculating how likely each word is to appear in spam vs ham. Classic and fast for text classification. |
| **Logistic Regression** | Finds the best combination of word weights to separate spam from ham. Surprisingly powerful for text tasks. |
| **Random Forest** | Builds many decision trees on different word features and votes on the final prediction. More powerful but slower. |

---

## 📊 The Dataset

This project uses the real **SMS Spam Collection dataset**, loaded directly from GitHub — no download needed!

| Property | Value |
|---|---|
| Total messages | ~5,574 SMS messages |
| Columns | `label` (ham/spam) and `message` (the text) |
| Source | Real SMS messages collected for spam research |

**Class breakdown:**
- **Ham** — the majority class (legitimate messages)
- **Spam** — the minority class (unwanted messages)

> Because there are far more ham messages than spam, the dataset is **imbalanced** — which is why F1 Score is used as the primary metric instead of Accuracy alone.

---

## 🔤 How Text Is Turned Into Numbers (The NLP Pipeline)

Machine learning models can't read words — they only understand numbers. This notebook transforms raw text into a numerical format through several steps:

### Step 1 — Text Cleaning
```
Original: "WINNER!! Call 08001 now to claim your FREE prize!!!"
Cleaned:  "winner call claim free prize"
```
- Convert to **lowercase**
- Remove numbers, punctuation, and special characters
- **Tokenize** — split into individual words
- Remove **stop words** (common words like "the", "is", "and" that carry no meaning)

### Step 2 — TF-IDF Vectorization
Converts the cleaned text into a **matrix of numbers** where each row is a message and each column is a word.

| | "free" | "call" | "winner" | "prize" | ... |
|---|---|---|---|---|---|
| Message 1 | 0.42 | 0.00 | 0.61 | 0.00 | ... |
| Message 2 | 0.00 | 0.33 | 0.00 | 0.55 | ... |

> **What is TF-IDF?**
> - **TF (Term Frequency)** — how often a word appears in a message
> - **IDF (Inverse Document Frequency)** — how rare that word is across all messages
> - Words like "free" and "winner" that appear often *in spam* but rarely in ham get a **high TF-IDF score**
> - Common words like "the" get a **low score** and are effectively ignored
>
> Top 3,000 words by TF-IDF importance are kept as features.

---

## 🔧 Feature Engineering

Two extra analyses are done to better understand the data:

| Feature | What It Reveals |
|---|---|
| **Message length** | Spam messages tend to be longer than ham messages on average |
| **TF-IDF word importance** | Top 20 words with highest average TF-IDF scores — the most "spammy" words |

---

## 📊 Visualisations in This Notebook

| Chart | What It Shows |
|---|---|
| **Class Distribution Bar Chart** | How many ham vs spam messages are in the dataset |
| **Top 15 Spam Words** | Most frequent words found in spam messages (after removing stop words) |
| **Word Cloud** | A visual map of spam words — bigger = more frequent |
| **Confusion Matrices** | Where each model got predictions right and wrong |

---

## 📁 Project Steps (Step-by-Step)

| Step | What Happens |
|---|---|
| **1** | Install `wordcloud` library if not already installed |
| **2** | Import all libraries and download NLTK data (stopwords, tokenizer) |
| **3** | Load the SMS Spam Collection dataset from GitHub |
| **4–6** | Explore the data — info, statistics, shape |
| **7** | Check for missing values |
| **8** | Check and remove duplicate messages |
| **9** | Bar chart — visualise class balance (ham vs spam) |
| **10** | Analyse message lengths by class |
| **11** | Plot top 15 most frequent words in spam messages |
| **12** | Generate a word cloud from spam messages |
| **13** | Clean text — lowercase, remove punctuation, tokenize, remove stop words |
| **14** | Encode labels: ham → 0, spam → 1 |
| **15** | Apply TF-IDF vectorization (top 5,000 features) |
| **16** | Identify top 20 features by TF-IDF importance |
| **17** | Re-apply TF-IDF keeping only top 3,000 features (feature selection) |
| **18** | 80/20 train-test split |
| **19** | Define a reusable helper function to evaluate any model |
| **20** | Train and evaluate **Naive Bayes** |
| **21** | Train and evaluate **Logistic Regression** |
| **22** | Train and evaluate **Random Forest** |
| **23** | Plot confusion matrices for all 3 models |
| **24** | Compare all models in a summary table sorted by F1 Score |
| **25** | Print the best-performing model |
| **26** | Final interpretation — Precision vs Recall trade-off explained |

---

## 📏 How Do We Measure Performance?

| Metric | What It Means for Spam Detection |
|---|---|
| **Accuracy** | Overall percentage of messages classified correctly |
| **Precision** | Of emails flagged as spam, how many actually are spam? (Avoids blocking legit emails) |
| **Recall** | Of all actual spam emails, how many did we catch? (Avoids missing spam) |
| **F1 Score** | Balance between Precision and Recall — the **primary metric** here |

### ⚖️ The Spam Filter Trade-off

| Error Type | What Happens | How Bad? |
|---|---|---|
| **False Positive** (ham flagged as spam) | A legitimate email lands in the spam folder | ⚠️ Annoying — user might miss an important email |
| **False Negative** (spam not caught) | A spam message reaches the inbox | ⚠️ Annoying — but not as damaging |

> Unlike medical problems (where missing a disease is catastrophic), spam detection requires **balancing both errors**. This is why **F1 Score** — which balances Precision and Recall — is used as the main metric to rank models.

---

## 💡 Key Concepts You'll Learn

| Concept | What It Means |
|---|---|
| **NLP** (Natural Language Processing) | Teaching machines to understand and work with human language |
| **Tokenization** | Splitting text into individual words or tokens |
| **Stop Words** | Common words (the, is, and) that are removed because they carry no useful signal |
| **TF-IDF** | A scoring method that highlights words important to a document but rare across all documents |
| **Vectorization** | Converting text into a matrix of numbers so ML models can process it |
| **Word Cloud** | A visual where word size reflects how often it appears |
| **Naive Bayes** | A fast probabilistic classifier that works especially well for text |
| **Class Imbalance** | When one category (ham) has far more examples than another (spam) |
| **F1 Score** | A single number balancing Precision and Recall — used when both false positives and false negatives matter |
| **Confusion Matrix** | A table showing correct vs incorrect predictions broken down by class |

---

## ⚙️ Requirements

```bash
pip install numpy pandas matplotlib scikit-learn nltk wordcloud
```

> `wordcloud` is automatically installed by Cell 1 of the notebook if it's not already present.

---

## ▶️ How to Run

1. Open a terminal and navigate to the project folder
2. Launch Jupyter:

```bash
jupyter notebook email_spam_detection_1784396424238.ipynb
```

3. Run all cells from top to bottom using **Kernel → Restart & Run All**

> ⚠️ **Internet required** — the dataset is downloaded from GitHub in Cell 3. Make sure you're connected before running.

---

## 🙋 Need Help?

If something doesn't work:
- Make sure all libraries are installed (`pip install numpy pandas matplotlib scikit-learn nltk wordcloud`)
- Ensure you have an **internet connection** — the dataset and NLTK data files download automatically
- Run cells **in order** from top to bottom
- If you get a "variable not defined" error, go to **Kernel → Restart & Run All**
- If `wordcloud` fails to install, try manually: `pip install wordcloud` in your terminal
