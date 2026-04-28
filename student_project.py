import streamlit as st
from pathlib import Path
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import plotly.express as px

nltk.download('vader_lexicon')

folder_path = Path("diary")

texts = {}

for file in folder_path.glob("*.txt"):
    texts[file.name] = file.read_text(encoding="utf-8")

analyzer = SentimentIntensityAnalyzer()

positive_score = {}
negative_score = {}
for k, v in texts.items():
    positive_score[k] = analyzer.polarity_scores(v)["pos"]
    negative_score[k] = analyzer.polarity_scores(v)["neg"]

st.title("Diary Tone")

st.subheader("Positivity")
positivity_scores = [float(i) for i in positive_score.values()]
positive_dates = [i.strip(".txt") for i in positive_score.keys()]
pos_figure = px.line(x=positive_dates, y=positivity_scores)
st.plotly_chart(pos_figure)

st.subheader("Negativity")
negativity_scores = [float(i) for i in negative_score.values()]
negative_dates = [i.strip(".txt") for i in negative_score.keys()]
neg_figure = px.line(x=negative_dates, y=negativity_scores)
st.plotly_chart(neg_figure)