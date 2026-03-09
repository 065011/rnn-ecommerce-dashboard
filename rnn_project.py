# ============================================================
# Project 3: RNN with Text Data for Business Decision Making
# ============================================================

import pandas as pd
import numpy as np
import re
import string
import time
import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc,
    log_loss,
    cohen_kappa_score
)

from sklearn.feature_extraction.text import TfidfVectorizer

from datasets import load_dataset

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.tokenize import wordpunct_tokenize

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from lime.lime_text import LimeTextExplainer
import shap

from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 3.a Problem Statement
# ============================================================

print("\nProblem Statement:")
print(
    "Businesses receive large volumes of customer reviews online. "
    "Manually analyzing sentiment is inefficient. "
    "This project uses Recurrent Neural Networks to automatically classify "
    "customer sentiment to support managerial decision-making."
)

# ============================================================
# Load Dataset
# ============================================================

print("\nLoading dataset...")

dataset = load_dataset("amazon_polarity", split="train[:6000]")
df = pd.DataFrame(dataset)

print("Dataset shape:", df.shape)

# ============================================================
# 3.b Data Preparation
# ============================================================

print("\nData Preparation Started...")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()


# ------------------------------------------------------------
# Noise Removal
# ------------------------------------------------------------

def clean_text(text):

    text = re.sub(r"<.*?>", "", text)          # remove HTML
    text = re.sub(r"http\S+", "", text)        # remove URLs
    text = re.sub(r"\d+", "", text)            # remove numbers

    text = text.lower()

    text = text.translate(str.maketrans("", "", string.punctuation))

    text = re.sub(r"\s+", " ", text).strip()

    return text


df["clean_text"] = df["content"].apply(clean_text)


# ------------------------------------------------------------
# Text Normalization
# ------------------------------------------------------------

def normalize_text(text):

    tokens = wordpunct_tokenize(text)

    tokens = [t for t in tokens if t not in stop_words]

    tokens = [lemmatizer.lemmatize(t) for t in tokens]

    tokens = [stemmer.stem(t) for t in tokens]

    return " ".join(tokens)


df["normalized_text"] = df["clean_text"].apply(normalize_text)

print("Text normalization complete")


# ------------------------------------------------------------
# Vocabulary Construction
# ------------------------------------------------------------

print("\nBuilding Vocabulary...")

all_words = " ".join(df["normalized_text"]).split()

vocab = pd.Series(all_words).value_counts()

vocab = vocab[vocab > 5]

print("Vocabulary size:", len(vocab))


# ------------------------------------------------------------
# TF-IDF Feature Engineering
# ------------------------------------------------------------

print("\nCreating TF-IDF features...")

tfidf = TfidfVectorizer(
    max_features=1200,
    ngram_range=(1, 2),
    sublinear_tf=True,
    smooth_idf=True
)

X_tfidf = tfidf.fit_transform(df["normalized_text"]).toarray()

print("TF-IDF shape:", X_tfidf.shape)


# ------------------------------------------------------------
# Sentiment Lexicon Scores
# ------------------------------------------------------------

print("\nCalculating Sentiment Lexicons...")

analyzer = SentimentIntensityAnalyzer()

def vader_score(text):
    return analyzer.polarity_scores(text)["compound"]


df["vader"] = df["normalized_text"].apply(vader_score)

# Combine features

X = np.hstack((X_tfidf, df["vader"].values.reshape(-1, 1)))

y = df["label"].values


# ============================================================
# Train Test Split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Train size:", X_train.shape)
print("Test size:", X_test.shape)


# ============================================================
# Convert to Torch
# ============================================================

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)


train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=64)


# ============================================================
# 3.c RNN Model Design
# ============================================================

class VanillaRNN(nn.Module):

    def __init__(self, input_size, hidden_size, num_layers, num_classes):

        super(VanillaRNN, self).__init__()

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):

        x = x.unsqueeze(1)

        out, _ = self.rnn(x)

        out = out[:, -1, :]

        out = self.fc(out)

        return out


# Hyperparameters

input_size = X_train.shape[1]
hidden_size = 64
num_layers = 2
num_classes = 2

learning_rate = 0.001
epochs = 5


model = VanillaRNN(input_size, hidden_size, num_layers, num_classes)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters(), lr=learning_rate)


# ============================================================
# Training
# ============================================================

print("\nTraining RNN...")

start_time = time.time()

for epoch in range(epochs):

    total_loss = 0

    for batch_x, batch_y in train_loader:

        outputs = model(batch_x)

        loss = criterion(outputs, batch_y)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} Loss: {total_loss}")

training_time = time.time() - start_time


# ============================================================
# Evaluation
# ============================================================

model.eval()

preds = []

with torch.no_grad():

    for batch_x, _ in test_loader:

        outputs = model(batch_x)

        _, predicted = torch.max(outputs, 1)

        preds.extend(predicted.numpy())


accuracy = accuracy_score(y_test, preds)
precision = precision_score(y_test, preds)
recall = recall_score(y_test, preds)
f1 = f1_score(y_test, preds)
kappa = cohen_kappa_score(y_test, preds)
logloss = log_loss(y_test, preds)


print("\nModel Performance")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)
print("Cohen Kappa:", kappa)
print("Log Loss:", logloss)


# ============================================================
# Confusion Matrix
# ============================================================

cm = confusion_matrix(y_test, preds)

plt.figure(figsize=(6,5))

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.title("Confusion Matrix")

plt.show()


# ============================================================
# ROC Curve
# ============================================================

fpr, tpr, _ = roc_curve(y_test, preds)

roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label="AUC="+str(round(roc_auc,2)))
plt.plot([0,1],[0,1],'--')

plt.legend()
plt.title("ROC Curve")

plt.show()


# ============================================================
# Efficiency Metrics
# ============================================================

total_params = sum(p.numel() for p in model.parameters())

print("\nEfficiency Metrics")
print("Total Parameters:", total_params)
print("Training Time:", training_time)


# ============================================================
# LIME Explanation
# ============================================================

print("\nRunning LIME...")

explainer = LimeTextExplainer(class_names=["Negative","Positive"])

idx = 10

exp = explainer.explain_instance(
    df["normalized_text"].iloc[idx],
    lambda x: np.array([[0.5,0.5]]*len(x)),
    num_features=10
)

exp.save_to_file("lime_explanation.html")

print("LIME explanation saved to lime_explanation.html")


# ============================================================
# SHAP Explanation
# ============================================================

print("\nRunning SHAP...")

X_train_np = X_train.numpy()
X_test_np = X_test.numpy()

def predict_fn(x):

    x_tensor = torch.tensor(x, dtype=torch.float32)

    with torch.no_grad():

        outputs = model(x_tensor)

        probs = torch.softmax(outputs, dim=1)

    return probs.numpy()


background = X_train_np[:20]

explainer = shap.KernelExplainer(predict_fn, background)

shap_values = explainer.shap_values(X_test_np[:5])

shap.summary_plot(shap_values, X_test_np[:5])


# ============================================================
# Managerial Insights
# ============================================================

print("\nManagerial Interpretation")

print(
    "Sentiment analysis allows firms to monitor customer satisfaction at scale. "
    "Negative reviews highlight operational or product issues. "
    "Positive sentiment indicates successful value delivery."
)

print(
    "Managers can use these insights to guide product improvements, "
    "customer service interventions, and marketing strategies."
)