# 🎬 Movie Recommendation System

## 📌 Project Overview
This project implements a **Movie Recommendation System** using machine learning techniques to suggest movies based on user preferences.  
It uses the **MovieLens dataset** and provides recommendations through both **Collaborative Filtering** and **Content-Based Filtering** approaches.  
A **Streamlit web application** is used to interact with the system.

---

## 🎯 Objectives
- Recommend movies based on similar users (Collaborative Filtering)
- Recommend movies based on movie genres (Content-Based Filtering)
- Build an interactive web UI using Streamlit
- Return top 5 movie recommendations

---

## 🛠️ Tools & Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Jupyter Notebook

---

## 📊 Dataset
**MovieLens Latest Small Dataset**

Source: https://grouplens.org/datasets/movielens/

Files used:
- `movies.csv` → Movie details and genres
- `ratings.csv` → User ratings for movies

---

## 📁 Project Structure
movie-recommendation-system/
│
├── ml-latest-small/ml-latest-small
│ ├── movies.csv
│ └── ratings.csv
│
├── notebook.ipynb
├── app.py
├── requirements.txt
└── README.md


---

## ⚙️ Implementation Details

### 1️⃣ Data Preprocessing
- Loaded movies and ratings datasets
- Checked for missing values
- Merged datasets using `movieId`

---

### 2️⃣ Collaborative Filtering
- Created a user–movie rating matrix
- Used **Cosine Similarity** to find similar users
- Recommended movies based on ratings from similar users

---

### 3️⃣ Content-Based Filtering
- Used movie genres as features
- Converted genres into vectors using **TF-IDF Vectorization**
- Used cosine similarity to find similar movies

---

### 4️⃣ Streamlit Web Application
- User can choose recommendation type
- User can enter a User ID or select a movie
- Top 5 movie recommendations are displayed

---

## ▶️ How to Run the Project

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
