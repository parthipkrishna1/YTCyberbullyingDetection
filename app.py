import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from googleapiclient.discovery import build
from dotenv import load_dotenv
import os

# --------------------
# Load resources
# --------------------
nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

model = joblib.load("models/cyberbullying_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")

# --------------------
# YouTube API key
# --------------------
load_dotenv()
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")

# --------------------
# Helper functions
# --------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

def extract_video_id(url):
    pattern = r"(?:v=|\/)([0-9A-Za-z_-]{11}).*"
    match = re.search(pattern, url)
    return match.group(1) if match else None

def fetch_comments(video_id, max_comments=500):
    youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)

    comments = []
    next_page_token = None

    while len(comments) < max_comments:
        request = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=100,
            pageToken=next_page_token,
            textFormat="plainText"
        )

        response = request.execute()

        for item in response["items"]:
            comment = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
            comments.append(comment)
            if len(comments) >= max_comments:
                break

        next_page_token = response.get("nextPageToken")

        if not next_page_token:
            break

    return comments


def predict_comment(text):
    cleaned = clean_text(text)
    vec = tfidf.transform([cleaned])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0][1]

    return "Cyberbullying" if pred == 1 else "Normal", round(prob, 2)

# --------------------
# Streamlit UI
# --------------------
st.set_page_config(page_title="Cyberbullying Detector", layout="wide")

st.title("🚨 Cyberbullying Detection from YouTube Comments")
st.write("Paste a YouTube video link to analyze comments.")

url = st.text_input("YouTube Video URL")

max_comments = st.slider("Number of comments to analyze", 10, 500, 100)

if st.button("Analyze Comments"):
    video_id = extract_video_id(url)

    if not video_id:
        st.error("Invalid YouTube URL")
    else:
        with st.spinner("Fetching comments..."):
            comments = fetch_comments(video_id, max_comments)

        st.success(f"Fetched {len(comments)} comments")

        results = []
        for comment in comments:
            label, confidence = predict_comment(comment)
            results.append((comment, label, confidence))

        st.subheader("Results")

        for c, l, conf in results:
            if l == "Cyberbullying":
                st.markdown(f"🔴 **{l} ({conf})**  \n{c}")
            else:
                st.markdown(f"🟢 **{l} ({conf})**  \n{c}")

st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; font-size: 14px;'>
        Developed by <a href="https://github.com/parthipkrishna1" target="_blank">
        parthipkrishna1</a>
    </div>
    """,
    unsafe_allow_html=True
)
