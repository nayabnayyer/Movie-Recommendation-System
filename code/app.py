# 1. Import Libraries

import pandas as pd
import numpy as np
import ast
import pickle
import streamlit as st

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.neighbors import NearestNeighbors
from nltk.stem.porter import PorterStemmer
import difflib

# Streamlit Page Configuration

st.set_page_config(
    page_title="MovieVerse",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>

html, body, [class*="css"]{
    background:#0f172a;
    color:white;
}

.main{
    background:#0f172a;
}

.title{
    text-align:center;
    font-size:60px;
    font-weight:bold;
    color:white;
}

.subtitle{
    text-align:center;
    color:#94a3b8;
    font-size:20px;
    margin-bottom:30px;
}

div.stButton > button:first-child{
    background:#ef4444;
    color:white;
    border-radius:12px;
    border:none;
    padding:12px 30px;
    font-size:18px;
    font-weight:bold;
}

div.stButton > button:first-child:hover{
    background:#dc2626;
}

.movieCard{
    background:#1e293b;
    padding:20px;
    border-radius:15px;
    margin:10px;
    border:1px solid #334155;
}

.successBox{
    background:#064e3b;
    padding:15px;
    border-radius:12px;
    color:white;
}

</style>
""", unsafe_allow_html=True)

ps = PorterStemmer()

# 2. Load Dataset

movies = pd.read_csv(r"C:\Recommendation System\dataset\tmdb_5000_movies.csv")
credits = pd.read_csv(r"C:\Recommendation System\dataset\tmdb_5000_credits.csv")

# ==========================================
# 3. Merge Datasets
# ==========================================

movies = movies.merge(credits, left_on="id", right_on="movie_id")

# ==========================================
# 4. Select Required Columns
# ==========================================

movies = movies[['movie_id',
                 'title_x',
                 'overview',
                 'genres',
                 'keywords',
                 'cast',
                 'crew']]

movies = movies.rename(columns={"title_x": "title"})

# ==========================================
# 5. Remove Missing Values
# ==========================================

movies.dropna(inplace=True)

print("Dataset Shape:", movies.shape)

# ==========================================
# Extract Genres & Keywords
# ==========================================

def convert(text):
    L = []

    for i in ast.literal_eval(text):
        L.append(i["name"])

    return L

movies["genres"] = movies["genres"].apply(convert)
movies["keywords"] = movies["keywords"].apply(convert)

# ==========================================
# Extract Top 3 Cast Members
# ==========================================

def convert_cast(text):
    L = []

    counter = 0

    for i in ast.literal_eval(text):

        if counter != 3:
            L.append(i["name"])
            counter += 1
        else:
            break

    return L

movies["cast"] = movies["cast"].apply(convert_cast)

# ==========================================
# Extract Director
# ==========================================

def fetch_director(text):
    L = []

    for i in ast.literal_eval(text):
        if i["job"] == "Director":
            L.append(i["name"])
            break

    return L

movies["crew"] = movies["crew"].apply(fetch_director)

# ==========================================
# Remove Spaces
# ==========================================

def collapse(text):
    L = []

    for i in text:
        L.append(i.replace(" ", ""))

    return L

movies["genres"] = movies["genres"].apply(collapse)
movies["keywords"] = movies["keywords"].apply(collapse)
movies["cast"] = movies["cast"].apply(collapse)
movies["crew"] = movies["crew"].apply(collapse)

# ==========================================
# Convert Overview into List
# ==========================================

movies["overview"] = movies["overview"].apply(lambda x: x.split())

# ==========================================
# Create Tags
# ==========================================

movies["tags"] = (
    movies["overview"]
    + movies["genres"]
    + movies["keywords"]
    + movies["cast"]
    + movies["crew"]
)

# ==========================================
# Final Dataset
# ==========================================

new_df = movies[["movie_id", "title", "tags"]].copy()

# Convert list into string

new_df["tags"] = new_df["tags"].apply(lambda x: " ".join(x))

# Convert to lowercase

new_df["tags"] = new_df["tags"].apply(lambda x: x.lower())

print(new_df.head())
print(new_df.shape)

# ==========================================
# Bag of Words
# ==========================================

ps = PorterStemmer()

def stem(text):
    return " ".join([ps.stem(word) for word in text.split()])

new_df["tags"] = new_df["tags"].apply(stem)

cv = CountVectorizer(max_features=5000, stop_words="english")

vectors = cv.fit_transform(new_df["tags"]).toarray()

print("Vector Shape:", vectors.shape)

# ==========================================
# Train KNN Model
# ==========================================

knn = NearestNeighbors(
    n_neighbors=6,
    metric="cosine"
)

knn.fit(vectors)

print("KNN Model Trained Successfully!")

# ==========================================
# Recommendation Function
# ==========================================

def recommend(movie_name):

    movie_name = movie_name.lower().strip()

    matches = new_df[new_df["title"].str.lower()==movie_name]

    if matches.empty:

        suggestions = difflib.get_close_matches(
            movie_name,
            new_df["title"],
            n=5,
            cutoff=0.5
        )

        st.error("Movie not found!")

        if suggestions:

            st.write("Did you mean:")

            for s in suggestions:
                st.write("•", s)

        return

    movie_index = matches.index[0]

    distances, indices = knn.kneighbors(
        vectors[movie_index].reshape(1,-1)
    )

    st.success(f"Showing recommendations for **{new_df.iloc[movie_index].title}**")

    for i in range(1,len(indices[0])):

        idx=indices[0][i]

        similarity=(1-distances[0][i])*100

        st.markdown(f"""
        <div class="movieCard">

        <h3>🎥 {new_df.iloc[idx].title}</h3>

        Similarity Score:
        <b>{similarity:.2f}%</b>

        </div>
        """,unsafe_allow_html=True)


# Test

st.markdown("<h1 class='title'>🎬 MovieVerse</h1>", unsafe_allow_html=True)

st.markdown("<p class='subtitle'>Discover Movies You'll Love</p>", unsafe_allow_html=True)

movie = st.text_input(
    "Search Movie",
    placeholder="Type movie name..."
)

recommend_btn = st.button("Recommend")

if recommend_btn:

    if movie.strip() != "":
        recommend(movie)

    else:
        st.warning("Please enter a movie name.")

# ==========================================
# Save Files
# ==========================================

pickle.dump(new_df, open("movies.pkl", "wb"))
pickle.dump(knn, open("knn_model.pkl", "wb"))
pickle.dump(vectors, open("vectors.pkl", "wb"))

print("\nFiles Saved Successfully!")