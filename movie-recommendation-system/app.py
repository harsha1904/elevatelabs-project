import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
movies = pd.read_csv("ml-latest-small/ml-latest-small/movies.csv")
ratings = pd.read_csv("ml-latest-small/ml-latest-small/ratings.csv")

df = pd.merge(ratings, movies, on="movieId")
user_movie_matrix = df.pivot_table(
    index="userId",
    columns="movieId",
    values="rating"
).fillna(0)

user_similarity = cosine_similarity(user_movie_matrix)
user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_movie_matrix.index,
    columns=user_movie_matrix.index
)

def recommend_cf(user_id, top_n=5):
    similar_users = user_similarity_df[user_id].sort_values(ascending=False)[1:6]
    
    similar_users_ratings = ratings[
        ratings["userId"].isin(similar_users.index)
    ]
    
    recommendations = (
        similar_users_ratings.groupby("movieId")["rating"]
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
    )
    
    return movies[movies["movieId"].isin(recommendations.index)]
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["genres"])
movie_similarity = cosine_similarity(tfidf_matrix)

def recommend_content(movie_title, top_n=5):
    indices = pd.Series(movies.index, index=movies["title"])
    idx = indices[movie_title]
    
    sim_scores = list(enumerate(movie_similarity[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
    
    movie_indices = [i[0] for i in sim_scores]
    return movies.iloc[movie_indices]
st.title("🎬 Movie Recommendation System")

option = st.radio(
    "Choose Recommendation Type:",
    ["Collaborative Filtering", "Content-Based Filtering"]
)

if option == "Collaborative Filtering":
    user_id = st.number_input(
        "Enter User ID",
        min_value=1,
        max_value=int(ratings.userId.max())
    )

    if st.button("Recommend Movies"):
        results = recommend_cf(user_id)
        st.subheader("Recommended Movies")
        st.dataframe(results[["title", "genres"]])

else:
    movie_title = st.selectbox(
        "Select a Movie",
        movies["title"].values
    )

    if st.button("Recommend Similar Movies"):
        results = recommend_content(movie_title)
        st.subheader("Similar Movies")
        st.dataframe(results[["title", "genres"]])
