# 🎬 Movie Recommendation System

A content-based Movie Recommendation System built using **Python**, **Pandas**, **Scikit-learn**, and **Natural Language Processing (NLP)** techniques. This project recommends movies similar to a user's selected movie by analyzing genres, keywords, cast, crew, and movie overview using **TF-IDF/Count Vectorization** and **Cosine Similarity**.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📌 Project Overview

The objective of this project is to build a recommendation engine that suggests similar movies based on their content rather than user ratings.

The recommendation system processes movie metadata, extracts meaningful textual features, converts them into numerical vectors, and computes similarity scores to recommend the most relevant movies.

---

## 🚀 Features

- Movie recommendation based on content similarity
- Data preprocessing and cleaning
- Feature engineering using movie metadata
- Text vectorization
- Cosine Similarity based recommendation engine
- Fast movie lookup
- Modular notebook-based implementation
- Beginner-friendly code with detailed explanations

---

## 📂 Dataset

This project uses the **TMDB 5000 Movie Dataset**.

Files used:

- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv`

Dataset includes:

- Movie Title
- Genres
- Keywords
- Overview
- Cast
- Crew
- Production Information

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Pickle
- Jupyter Notebook

---

## 📁 Project Structure

```
Recommendation-System/
│
├── code/
│   ├── app.py
│
├── dataset/
│   ├── tmdb_5000_movies.csv
│   └── tmdb_5000_credits.csv
│
├── images/
│
├── README.md
├── requirements.txt
├── Report.pdf
└── .gitignore
```

---

## ⚙️ Project Workflow

### 1. Data Collection

- Load movie dataset
- Load credits dataset
- Merge datasets

### 2. Data Preprocessing

- Remove unnecessary columns
- Handle missing values
- Select useful features

### 3. Feature Engineering

Combine important textual features including:

- Genres
- Keywords
- Cast
- Crew
- Overview

Create a single text representation (tags) for every movie.

### 4. Text Vectorization

Convert movie tags into numerical vectors using:

- CountVectorizer

### 5. Similarity Calculation

Calculate similarity between every pair of movies using:

- Cosine Similarity

### 6. Recommendation

Given a movie title:

- Find its vector
- Calculate similarity scores
- Return the Top 5 most similar movies

---

## 📊 Sample Recommendation

Input:

```
Avatar
```

Output:

```
Titan A.E.
Guardians of the Galaxy
John Carter
Star Trek
Aliens
```

*(Recommendations may vary depending on preprocessing.)*

---

## ▶️ How to Run

Clone the repository

```bash
git clone https://github.com/YourUsername/Recommendation-System.git
```

Move into the project directory

```bash
cd Recommendation-System
```

Install dependencies

```bash
pip install -r requirements.txt
```

Open the notebooks

```bash
jupyter notebook
```

Run the notebooks in sequence.

---

## 📈 Future Improvements

- Streamlit Web Application
- Hybrid Recommendation System
- Collaborative Filtering
- Deep Learning-based Recommendations
- User Authentication
- Movie Posters using TMDB API
- Personalized Recommendations

---

## 🎓 Learning Outcomes

Through this project, I learned:

- Data preprocessing
- Feature engineering
- Natural Language Processing (NLP)
- Vectorization techniques
- Cosine Similarity
- Content-Based Recommendation Systems
- Model serialization using Pickle
- Git and GitHub workflow

---

## 👩‍💻 Author

**Nayab Nayyer**

Computer Science Graduate | Aspiring AI & Machine Learning Engineer

GitHub: https://github.com/nayabnayyer

---

## ⭐ Acknowledgements

- TMDB 5000 Movie Dataset
- Scikit-learn Documentation
- Pandas Documentation