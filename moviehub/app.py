import streamlit as st
import pandas as pd
from src.data_loader import load_movies, list_all_genres
from src.recommenders import fuzzy_search_titles, recommend_by_content, recommend_by_preferences, hybrid_recommend
from src import insights as inz
from src.ai_models import TfidfKnnRecommender, cluster_movies

st.set_page_config(page_title="AI Movie Hub", layout="wide")

# Dark theme styling
st.markdown(
    """
    <style>
    :root {
      --brand-primary: #6c5ce7;
      --brand-secondary: #00d4ff;
      --brand-accent: #ff8a00;
      --card-bg: linear-gradient(135deg, rgba(108,92,231,0.15), rgba(0,212,255,0.15));
      --dark-bg: #0f0f23;
      --dark-surface: #1a1a2e;
      --dark-text: #e0e0e0;
      --dark-text-secondary: #b0b0b0;
    }
    
    /* Dark theme for main app */
    .stApp { 
        background: linear-gradient(135deg, #0f0f23 0%, #16213e 50%, #0f0f23 100%);
        color: var(--dark-text);
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 { 
        color: var(--dark-text) !important; 
    }
    
    /* Text elements */
    .stMarkdown, .stText, .stSelectbox label, .stSlider label {
        color: var(--dark-text) !important;
    }
    
    /* Cards */
    .card { 
        padding: 1rem 1.25rem; 
        border-radius: 16px; 
        background: var(--card-bg); 
        border: 1px solid rgba(108,92,231,0.3);
        color: var(--dark-text);
    }
    
    .accent { 
        color: var(--brand-accent); 
        font-weight: 700; 
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] { 
        background: linear-gradient(180deg, #0f0f23, #1a1a2e);
        border-right: 1px solid rgba(108,92,231,0.2);
    }
    
    section[data-testid="stSidebar"] h1, 
    section[data-testid="stSidebar"] p, 
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label { 
        color: var(--dark-text) !important; 
    }
    
    /* Input fields */
    .stTextInput > div > div > input {
        background-color: var(--dark-surface) !important;
        color: var(--dark-text) !important;
        border: 1px solid rgba(108,92,231,0.3) !important;
    }
    
    .stSelectbox > div > div > select {
        background-color: var(--dark-surface) !important;
        color: var(--dark-text) !important;
        border: 1px solid rgba(108,92,231,0.3) !important;
    }
    
    /* Buttons */
    div.stButton>button { 
        background: linear-gradient(90deg, var(--brand-primary), var(--brand-secondary)); 
        color: white; 
        border: none; 
        border-radius: 999px; 
        padding: 0.5rem 1.1rem;
        box-shadow: 0 4px 12px rgba(108,92,231,0.3);
    }
    
    div.stButton>button:hover { 
        filter: brightness(1.1);
        box-shadow: 0 6px 16px rgba(108,92,231,0.4);
    }
    
    /* Dataframes */
    .stDataFrame { 
        border-radius: 12px; 
        overflow: hidden; 
        box-shadow: 0 6px 24px rgba(0,0,0,0.3);
        background-color: var(--dark-surface);
    }
    
    /* Metrics */
    .metric-container {
        background-color: var(--dark-surface);
        border-radius: 8px;
        padding: 1rem;
        border: 1px solid rgba(108,92,231,0.2);
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background-color: var(--dark-surface);
        border-radius: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        color: var(--dark-text-secondary);
    }
    
    .stTabs [aria-selected="true"] {
        color: var(--brand-primary);
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: var(--dark-surface);
        color: var(--dark-text);
    }
    
    /* File uploader */
    .stFileUploader > div {
        background-color: var(--dark-surface);
        border: 1px solid rgba(108,92,231,0.3);
        border-radius: 8px;
    }
    
    /* Multiselect */
    .stMultiSelect > div > div > div {
        background-color: var(--dark-surface);
        color: var(--dark-text);
    }
    
    /* Slider */
    .stSlider > div > div > div {
        background-color: var(--dark-surface);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data
def get_data() -> pd.DataFrame:
    return load_movies()

@st.cache_resource
def get_ai(df: pd.DataFrame) -> TfidfKnnRecommender:
    model = TfidfKnnRecommender(n_neighbors=15)
    model.fit(df)
    return model

def sidebar_navigation() -> str:
    st.sidebar.title("🍿 AI Movie Hub")
    st.sidebar.caption("Colorful insights and recommendations")
    # Data control
    if st.sidebar.button("🔄 Reload data"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
    return st.sidebar.radio("Navigation", ["Dashboard", "Smart Recommendations", "AI Lab", "Analysis", "Data Management", "About"], index=0)


def show_movie_details(movie_row: pd.Series, df: pd.DataFrame):
    """Display detailed movie information and related recommendations"""
    st.markdown("---")
    st.subheader(f"🎬 {movie_row['title']}")
    
    # Movie details in columns
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.markdown(f"**Genres:** {movie_row['genres']}")
        st.markdown(f"**IMDB Rating:** ⭐ {movie_row['imdb_rating']}/10")
    with col2:
        st.metric("Rating", f"{movie_row['imdb_rating']}")
    with col3:
        # Rating category
        rating = movie_row['imdb_rating']
        if rating >= 8.5:
            category = "🏆 Excellent"
        elif rating >= 7.5:
            category = "👍 Good"
        elif rating >= 6.5:
            category = "👌 Decent"
        else:
            category = "⚠️ Below Average"
        st.metric("Category", category)
    
    # Related movies
    st.subheader("🎯 Related Movies")
    related = recommend_by_content(df, movie_row['title'], top_k=6)
    if not related.empty:
        # Display as cards
        cols = st.columns(3)
        for i, (_, movie) in enumerate(related.iterrows()):
            with cols[i % 3]:
                st.markdown(
                    f"""
                    <div class="card" style="margin-bottom: 1rem;">
                        <h4 style="margin: 0 0 0.5rem 0; color: var(--brand-primary);">{movie['title']}</h4>
                        <p style="margin: 0 0 0.25rem 0; font-size: 0.9em; color: #666;">{movie['genres']}</p>
                        <p style="margin: 0; font-weight: bold; color: var(--brand-accent);">⭐ {movie['imdb_rating']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )


def dashboard(df: pd.DataFrame):
    st.header("🎬 Movie Dashboard")
    st.subheader("🔎 Smart Search")
    
    # Search suggestions
    st.markdown(
        """
        <div class="card" style="margin-bottom: 1rem;">
        <h4 style="margin: 0 0 0.5rem 0; color: var(--brand-primary);">💡 Search Examples:</h4>
        <p style="margin: 0 0 0.25rem 0; font-size: 0.9em; color: var(--dark-text-secondary);">
        <strong>Genres:</strong> "horror movies", "love movies", "action", "comedy", "drama"<br>
        <strong>Languages:</strong> "telugu movies", "tamil movies", "english movies"<br>
        <strong>Ratings:</strong> "top rated movies", "excellent movies", "good movies"<br>
        <strong>Titles:</strong> "RRR", "Inception", "Baahubali"
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    qcol, bcol, rcol = st.columns([4,1,1])
    with qcol:
        query = st.text_input("Search movies by title, genre, language, or rating", key="search", placeholder="Try: horror movies, telugu movies, top rated")
    with bcol:
        st.write("")
        go = st.button("Search")
    with rcol:
        st.write("")
        if st.button("Reload"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()
    
    results = fuzzy_search_titles(df, query, limit=10) if query or go else df.head(0)
    
    if not results.empty:
        titles = results['title'].tolist()
        default_index = 0
        selected_title = st.selectbox("Select a movie to view details", titles, index=default_index)
        selected_row = df[df['title'] == selected_title].iloc[0]
        show_movie_details(selected_row, df)
        with st.expander("Show search results table"):
            st.dataframe(results[['title','genres','imdb_rating']])

    st.subheader("🤖 AI-Powered Features")
    st.markdown(
        """
        <div class="card"> 
        <ul>
          <li>🎯 <span class="accent">Smart search</span> by genre, language, rating, or title</li>
          <li>🧠 Content-based recommendations from genres and ratings</li>
          <li>📈 Hybrid ranking blends similarity with ratings</li>
          <li>🧭 Personalized discovery by preferences</li>
          <li>🤖 <span class="accent">TF-IDF + KNN</span> AI similar movies</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def ai_lab(df: pd.DataFrame):
    st.header("🤖 AI Lab")
    model = get_ai(df)
    seed = st.text_input("Seed title for AI similarity", value="Inception", key="ai_seed")
    topk = st.slider("Similar movies (AI)", 3, 20, 8, key="ai_k")
    recs = model.recommend_similar(seed, top_k=topk)
    st.subheader("AI Similar Movies (TF-IDF + Nearest Neighbors)")
    st.dataframe(recs[['title','genres','imdb_rating','similarity']])

    st.subheader("AI Clusters (KMeans)")
    n_clusters = st.slider("Number of clusters", 3, 12, 8)
    clustered, _ = cluster_movies(df, n_clusters=n_clusters)
    st.dataframe(clustered[['title','genres','imdb_rating','cluster']].sort_values('cluster'))


def recommendations(df: pd.DataFrame):
    st.header("✨ Smart Recommendations")
    genres = list_all_genres(df)
    seed = st.text_input("Favorite/seed movie title", value="Inception")
    liked = st.multiselect("Preferred genres", options=genres, default=[g for g in ["Action","Drama","Romance","Thriller","Sci-Fi"] if g in genres])
    alpha = st.slider("Hybrid blend (content vs preferences)", 0.0, 1.0, 0.5, 0.05)
    topk = st.slider("How many?", 5, 30, 10)
    tab1, tab2, tab3 = st.tabs(["Content-based", "Preference-based", "Hybrid"])
    with tab1:
        cb = recommend_by_content(df, seed, top_k=topk)
        st.dataframe(cb[['title','genres','imdb_rating','score']])
    with tab2:
        pb = recommend_by_preferences(df, liked_genres=liked, top_k=topk)
        st.dataframe(pb[['title','genres','imdb_rating','score']])
    with tab3:
        hy = hybrid_recommend(df, seed, liked, alpha=alpha, top_k=topk)
        st.dataframe(hy[['title','genres','imdb_rating','score']])


def analysis(df: pd.DataFrame):
    st.header("📊 Analysis")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(inz.rating_distribution(df), use_container_width=True)
        st.plotly_chart(inz.top_movies(df, n=10), use_container_width=True)
    with c2:
        st.plotly_chart(inz.genre_breakdown(df), use_container_width=True)


def data_mgmt(df: pd.DataFrame):
    st.header("🗂️ Data Management")
    st.markdown("Upload a custom CSV with columns: `movie_id,title,genres,imdb_rating`.")
    file = st.file_uploader("Upload CSV", type=["csv"])
    if file is not None:
        try:
            new_df = pd.read_csv(file)
            required = {"movie_id","title","genres","imdb_rating"}
            if not required.issubset(set(new_df.columns)):
                st.error("Missing required columns.")
            else:
                st.session_state['custom_df'] = new_df
                st.success("Loaded custom dataset for this session.")
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")
    current = st.session_state.get('custom_df', df)
    st.dataframe(current.head(50))


def about():
    st.header("ℹ️ About")
    st.write("All-Python demo showcasing search, recommendations, and analysis.")


def main():
    base_df = get_data()
    df = st.session_state.get('custom_df', base_df)
    page = sidebar_navigation()
    if page == "Dashboard":
        dashboard(df)
    elif page == "Smart Recommendations":
        recommendations(df)
    elif page == "AI Lab":
        ai_lab(df)
    elif page == "Analysis":
        analysis(df)
    elif page == "Data Management":
        data_mgmt(df)
    else:
        about()


if __name__ == "__main__":
    main()
