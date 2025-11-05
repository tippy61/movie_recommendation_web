import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer
import ast
import kagglehub

@st.cache_data
def load_data():
    st.write("📦 Downloading TMDB Movie Metadata dataset...")
    path = kagglehub.dataset_download("tmdb/tmdb-movie-metadata")
    file_path = f"{path}/tmdb_5000_movies.csv"

    df = pd.read_csv(file_path)
    df = df[['id', 'title', 'genres', 'keywords', 'overview', 'vote_average', 'vote_count']]
    df = df.dropna(subset=['overview'])
    def extract_names(x):
        try:
            items = ast.literal_eval(x)
            names = [d['name'] for d in items]
            return " ".join(names)
        except:
            return ""

    df['genres'] = df['genres'].apply(extract_names)
    df['keywords'] = df['keywords'].apply(extract_names)
    df['combined'] = df['overview'] + " " + df['genres'] + " " + df['keywords']
    vectorizer = CountVectorizer(stop_words='english')
    count_matrix = vectorizer.fit_transform(df['combined'])
    cosine_sim = cosine_similarity(count_matrix, count_matrix)

    return df, cosine_sim

df, cosine_sim = load_data()

def recommend_movie(selected_movie, num=5):
    idx = df[df['title'].str.lower() == selected_movie.lower()].index
    if len(idx) == 0:
        st.warning(f"Movie '{selected_movie}' not found in dataset.")
        return pd.DataFrame()

    idx = idx[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:num+1]
    movie_indices = [i[0] for i in sim_scores]
    rec_df = df.loc[movie_indices, ['title', 'genres', 'vote_average', 'vote_count', 'overview']].reset_index(drop=True)
    rec_df['poster_path'] = rec_df['title'].apply(get_poster_omdb)
    return rec_df

def visualize_genre_distribution(df):
    """Show a dark-themed genre distribution bar chart with fixed counting."""
    st.subheader("🎭 Movie Genre Distribution")
    genre_counts = {}
    for gstring in df['genres'].dropna():
        genres = gstring.split(',') if ',' in gstring else gstring.split(' ')
        for g in genres:
            g = g.strip()
            if g:
                genre_counts[g] = genre_counts.get(g, 0) + 1
    genre_df = pd.DataFrame(genre_counts.items(), columns=['Genre', 'Count'])
    genre_df = genre_df.sort_values(by='Count', ascending=True)
    plt.style.use("dark_background")
    sns.set_theme(style="darkgrid")
    fig, ax = plt.subplots(figsize=(8, 6))

    sns.barplot(data=genre_df, x='Count', y='Genre', palette='Blues_r', ax=ax)

    ax.set_title("Most Common Movie Genres", color="#A5C8FF", fontsize=14, pad=10)
    ax.set_xlabel("Number of Movies", color="#AFCBFF")
    ax.set_ylabel("Genre", color="#AFCBFF")
    ax.tick_params(colors="#C6D4E1", labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.patch.set_facecolor("#0E1A2B")
    ax.set_facecolor("#0E1A2B")
    if len(genre_df) > 15:
        genre_df = genre_df.tail(15)
        ax.clear()
        sns.barplot(data=genre_df, x='Count', y='Genre', palette='Blues_r', ax=ax)
        ax.set_title("Top 15 Most Common Movie Genres", color="#A5C8FF", fontsize=14, pad=10)
        ax.set_xlabel("Number of Movies", color="#AFCBFF")
        ax.set_ylabel("Genre", color="#AFCBFF")
        ax.tick_params(colors="#C6D4E1")

    st.pyplot(fig)

import streamlit as st
import pandas as pd
import requests

def get_poster_omdb(title):
    key = "a63463e3"
    url = f"http://www.omdbapi.com/?t={title}&apikey={key}"
    data = requests.get(url).json()
    return data.get("Poster", "https://via.placeholder.com/200x300?text=No+Image")


def show_top_rated(df, n=10):
    filtered_df = df[df['vote_count'] >= 100]
    top_rated = filtered_df.sort_values(by='vote_average', ascending=False).head(n)
    
    st.subheader("⭐ Top Rated Movies ")
    for i, row in top_rated.iterrows():
        if 'homepage' in df.columns and pd.notna(row['homepage']):
            url = row['homepage']
        elif 'id' in df.columns:
            url = f"https://www.themoviedb.org/movie/{row['id']}"
        else:
            url = f"https://en.wikipedia.org/wiki/{row['title'].replace(' ', '+')}_movie"
        if 'poster_path' in df.columns and pd.notna(row['poster_path']):
            poster_url = f"https://image.tmdb.org/t/p/w200{row['poster_path']}"
        else:
            poster_url = get_poster_omdb(row['title'])

        col1, col2 = st.columns([1, 3])
        with col1:
            st.image(poster_url, width=150)
        with col2:
            st.markdown(f"### 🎬 [{row['title']}]({url})")
            st.write(f"⭐ **Rating:** {row['vote_average']}  ({row['vote_count']} votes)")
            if 'overview' in df.columns and isinstance(row['overview'], str):
                st.caption(row['overview'][:250] + ("..." if len(row['overview']) > 250 else ""))
        st.markdown("---")

st.title("🎬 Movie Recommendation System")
st.markdown("")

menu = st.sidebar.selectbox(
    "Choose an option",
    ["Home", "Recommend Movies", "Visualize Genres", "Search by Genre", "Top Rated Movies"]
)

if menu == "Home":
    st.image("https://user-images.githubusercontent.com/86877457/132905471-3ef27af4-ecc6-44bf-a47c-5ccf2250410c.jpg", width=500)
    st.write("Welcome to the Movie Recommendation Web App!")
    st.write(f"Total movies in dataset: {len(df)}")
    st.write("Try typing a movie name in the sidebar to get started 🎥")

elif menu == "Recommend Movies":
    movie_list = df['title'].sort_values().tolist()
    selected_movie = st.selectbox("🎬 Select a movie:", movie_list)
    num = st.slider("Number of recommendations:", 3, 10, 5)

    if st.button("Get Recommendations"):
        results = recommend_movie(selected_movie, num)

        if results is not None and len(results) > 0:
            st.subheader(f"🎯 Movies similar to **{selected_movie}**:")

            for i, row in results.iterrows():
                if 'poster_path' in df.columns and pd.notna(row['poster_path']):
                    poster_url = f"https://image.tmdb.org/t/p/w200{row['poster_path']}"
                else:
                    poster_url = get_poster_omdb(row['title'])
                col1, col2 = st.columns([1, 3])
                with col1:
                    st.image(poster_url, width=150)
                with col2:
                    st.markdown(f"### 🎬 {row['title']}")
                    st.write(f"⭐ **Rating:** {row['vote_average']}")
                    if 'genres' in row and isinstance(row['genres'], str):
                        st.write(f"🎞️ **Genres:** {row['genres']}")
                    if 'overview' in row and isinstance(row['overview'], str):
                        st.caption(row['overview'][:250] + ("..." if len(row['overview']) > 250 else ""))
                st.markdown("---")
        else:
            st.warning("No similar movies found. Try another title.")
elif menu == "Search by Genre":
    st.subheader("🎭 Explore Movies by Genre")

    genres_list = sorted(set(g for gs in df['genres'].dropna() for g in gs.split()))
    selected_genre = st.selectbox("Choose a genre:", genres_list)

    if st.button("Show Movies"):
        genre_movies = df[df['genres'].str.contains(selected_genre, case=False, na=False)].head(10)
        if genre_movies.empty:
            st.warning("No movies found for this genre.")
        else:
            for _, row in genre_movies.iterrows():
                col1, col2 = st.columns([1, 3])
                with col1:
                    poster_url = get_poster_omdb(row['title'])
                    st.image(poster_url, width=150)
                with col2:
                    st.markdown(f"### 🎬 {row['title']}")
                    st.write(f"⭐ **Rating:** {row['vote_average']} ({row['vote_count']} votes)")
                    st.caption(row['overview'][:250] + ("..." if len(row['overview']) > 250 else ""))
                st.markdown("---")
elif menu == "Visualize Genres":
    st.subheader("🎨 Movie Genre Popularity")
    visualize_genre_distribution(df)

elif menu == "Top Rated Movies":
    show_top_rated(df)

st.markdown("---")
st.caption("For computer programing project Group: BCC 172 💜💛")
