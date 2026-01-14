# IMDB Sentiment Analysis using NLP and Machine Learning

This project implements a complete Natural Language Processing (NLP) pipeline
for sentiment analysis on the IMDB movie reviews dataset. The aim is to extract
meaningful patterns from large-scale text data using traditional NLP techniques
and machine learning classifiers.

The work is applying text preprocessing, feature engineering, visual analytics, model comparison,
dimensionality reduction, and result interpretation.

---

## Dataset

The IMDB dataset contains 50,000 movie reviews evenly distributed between
positive and negative sentiment classes. Reviews are labelled and split into
training and testing sets using a stratified approach to preserve class balance.

Source: Kaggle at https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews/data

---

## Project Structure

sentiment_analysis/
├── data/
│ └── raw/
│ └── IMDB_Dataset.csv
├── notebooks/
│ └── 01_preprocessing.ipynb
├── src/
│ ├── preprocessing.py
│ ├── visualization.py
│ ├── models.py
│ └── evaluation.py
├── outputs/
│ ├── figures/
│ └── results/
├── requirements.txt
└── README.md


---

## NLP Preprocessing

The following NLP steps are applied to the raw text data:

- Text cleaning (lowercasing, punctuation and HTML removal)
- Tokenisation
- Stopword removal
- TF-IDF vectorisation with unigram and bigram features

These steps transform unstructured text into numerical feature vectors suitable
for traditional machine learning models.

---

## Visual Analytics

Exploratory analysis is performed using visual techniques, including:

- Word clouds to highlight dominant terms in the dataset
- Frequency bar charts of the most common tokens
- Class-specific visualisations for positive and negative reviews

These visuals support the identification of sentiment-related patterns
in the data.

---

## Models Used

Two traditional machine learning classifiers are trained and evaluated using
the same TF-IDF feature representation:

- **Multinomial Naive Bayes**
- **Logistic Regression**

Using multiple classifiers enables a fair performance comparison and highlights
the strengths and limitations of different learning approaches.

---

## Dimensionality Reduction

To improve computational efficiency and explore feature compression, dimensionality
reduction techniques are applied:

- **Chi-Square Feature Selection**: Reduces the feature space from 20,000 to 5,000
  by selecting the most discriminative features based on statistical dependence
  with the target labels.

- **Principal Component Analysis (PCA)**: Further compresses the feature space to
  300 components, capturing approximately 33.8% of the variance while maintaining
  87.63% accuracy.

Results demonstrate that dimensionality reduction significantly reduces training
time with only a modest drop in accuracy:

| Stage                          | Features | Accuracy | Training Time (s) |
|--------------------------------|----------|----------|-------------------|
| Baseline TF-IDF                | 20,000   | 90.11%   | 0.405             |
| Chi-Square Feature Selection   | 5,000    | 89.13%   | 0.365             |
| Chi-Square + PCA               | 300      | 87.63%   | 0.359             |

This makes the approach suitable for resource-constrained environments while
maintaining strong predictive performance.

---

## Evaluation and Analysis

Model performance is evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrices

Misclassified examples are extracted and analysed to understand common sources
of error, such as negation, mixed sentiment, and ambiguous language.

Results, confusion matrices, classification reports, and misclassified samples
are saved in the `outputs/results` directory for reproducibility.

---

## Requirements

All required Python dependencies are listed in `requirements.txt`.  
The project does not require HDP or distributed execution and can be run locally.

---

## Execution

Run the notebook `notebooks/01_preprocessing.ipynb` from top to bottom to
reproduce all preprocessing steps, visualisations, model training, dimensionality
reduction experiments, and results.