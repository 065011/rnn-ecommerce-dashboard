import streamlit as st
import pandas as pd
import re
import matplotlib.pyplot as plt
from collections import Counter
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud
import feedparser
import numpy as np

# Page configuration
st.set_page_config(page_title="Ecommerce Sentiment Dashboard", layout="wide")

st.title("🛒 Ecommerce Sentiment Analytics Dashboard")
st.write("Analyze customer sentiment in ecommerce reviews using NLP.")

# Initialize sentiment analyzer
analyzer = SentimentIntensityAnalyzer()

# Text cleaning
def clean_text(text):

    text = re.sub(r'<.*?>','',str(text))
    text = re.sub(r'http\S+','',text)
    text = re.sub(r'[^a-zA-Z\s]','',text)

    return text.lower().strip()

# Normalize text
def normalize(text):

    tokens = text.split()

    return " ".join(tokens)

# Sidebar
st.sidebar.header("Dashboard Info")

st.sidebar.write("""
Features:
• Real-time sentiment prediction  
• Sentiment probability visualization  
• Word frequency analysis  
• Word cloud generation  
• Dataset sentiment insights  
• KPI metrics  
• Sentiment trend analysis  
• Live ecommerce news sentiment
""")

# USER INPUT
st.header("✍ Enter Ecommerce Review")

review = st.text_area("Type a review to analyze")

if review != "":

    cleaned = clean_text(review)
    processed = normalize(cleaned)

    vader = analyzer.polarity_scores(processed)

    score = vader["compound"]
    pos = vader["pos"]
    neg = vader["neg"]
    neu = vader["neu"]

    # Sentiment logic
    if neu >= 0.6:
        sentiment = "Neutral"
    elif score >= 0.2:
        sentiment = "Positive"
    elif score <= -0.2:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    st.subheader("Sentiment Result")

    if sentiment == "Positive":
        st.success("😊 Positive Sentiment")

    elif sentiment == "Negative":
        st.error("😡 Negative Sentiment")

    else:
        st.warning("😐 Neutral Sentiment")

    st.write("Sentiment Score:", score)

    # KPI CARDS
    st.subheader("📊 Sentiment KPI Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric("Positive Score", round(pos,3))
    col2.metric("Neutral Score", round(neu,3))
    col3.metric("Negative Score", round(neg,3))

    # Sentiment probability chart
    st.subheader("Sentiment Probability")

    labels = ["Negative","Neutral","Positive"]
    probs = [neg, neu, pos]

    fig, ax = plt.subplots()

    ax.bar(labels, probs)

    ax.set_ylabel("Score")

    st.pyplot(fig)

    # Word frequency
    st.subheader("Word Frequency Analysis")

    words = processed.split()

    freq = Counter(words)

    common = freq.most_common(10)

    if len(common) > 0:

        w = [x[0] for x in common]
        c = [x[1] for x in common]

        fig2, ax2 = plt.subplots()

        ax2.bar(w, c)

        ax2.set_title("Top Words")

        st.pyplot(fig2)

    # Word cloud
    st.subheader("Word Cloud")

    wc = WordCloud(width=800,height=400,background_color="white").generate(processed)

    fig3, ax3 = plt.subplots()

    ax3.imshow(wc)

    ax3.axis("off")

    st.pyplot(fig3)

# DATASET SECTION
st.divider()

st.header("📊 Ecommerce Dataset Insights")

sample_reviews = [
"great product quality",
"delivery was late",
"excellent packaging and service",
"bad experience with this item",
"average product quality",
"fantastic shopping experience",
"terrible shipping time",
"very fast delivery",
"poor durability",
"product works as expected"
]

df = pd.DataFrame(sample_reviews, columns=["review"])

scores = []
sentiments = []

for text in df["review"]:

    s = analyzer.polarity_scores(text)["compound"]

    scores.append(s)

    if s >= 0.2:
        sentiments.append("Positive")
    elif s <= -0.2:
        sentiments.append("Negative")
    else:
        sentiments.append("Neutral")

df["sentiment_score"] = scores
df["sentiment"] = sentiments

st.dataframe(df)

# Sentiment distribution chart
st.subheader("Sentiment Distribution")

counts = df["sentiment"].value_counts()

fig4, ax4 = plt.subplots()

ax4.pie(counts, labels=counts.index, autopct="%1.1f%%")

st.pyplot(fig4)

# Sentiment Trend Graph
st.subheader("📈 Sentiment Trend Analysis")

trend_scores = []

for text in df["review"]:
    score = analyzer.polarity_scores(text)["compound"]
    trend_scores.append(score)

trend_df = pd.DataFrame({
    "Review Index": range(len(trend_scores)),
    "Sentiment Score": trend_scores
})

fig5, ax5 = plt.subplots()

ax5.plot(
    trend_df["Review Index"],
    trend_df["Sentiment Score"],
    marker="o"
)

ax5.set_title("Sentiment Trend Across Reviews")
ax5.set_xlabel("Review Index")
ax5.set_ylabel("Sentiment Score")

st.pyplot(fig5)

# LIVE NEWS
st.divider()

st.header("📰 Live Ecommerce Industry News")

rss_url = "https://news.google.com/rss/search?q=ecommerce"

news_feed = feedparser.parse(rss_url)

articles = news_feed.entries[:5]

for article in articles:

    title = article.title
    link = article.link

    sentiment_score = analyzer.polarity_scores(title)["compound"]

    if sentiment_score >= 0.2:
        label = "Positive"
    elif sentiment_score <= -0.2:
        label = "Negative"
    else:
        label = "Neutral"

    st.write("###", title)

    st.write("Sentiment:", label)

    st.write(link)

    st.write("---")

st.write("Dashboard built using Streamlit and NLP techniques.")