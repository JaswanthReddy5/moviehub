import os
import pandas as pd
from typing import List

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(BASE_DIR, '..', 'data'))
DATA_PATH = os.path.join(DATA_DIR, 'movies.csv')


def _ensure_demo_dataset() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(DATA_PATH):
        return
    demo_rows = [
        {"movie_id": 1, "title": "The Matrix", "genres": "Action|Sci-Fi|English", "imdb_rating": 8.7},
        {"movie_id": 2, "title": "Inception", "genres": "Action|Sci-Fi|Thriller|English", "imdb_rating": 8.8},
        {"movie_id": 3, "title": "Interstellar", "genres": "Adventure|Drama|Sci-Fi|English", "imdb_rating": 8.6},
        {"movie_id": 4, "title": "The Dark Knight", "genres": "Action|Crime|Drama|English", "imdb_rating": 9.0},
        {"movie_id": 5, "title": "Parasite", "genres": "Drama|Thriller|Korean", "imdb_rating": 8.6},
        {"movie_id": 6, "title": "La La Land", "genres": "Comedy|Drama|Music|English", "imdb_rating": 8.0},
        {"movie_id": 7, "title": "Spirited Away", "genres": "Animation|Adventure|Family|Japanese", "imdb_rating": 8.6},
        {"movie_id": 8, "title": "Avengers: Endgame", "genres": "Action|Adventure|Sci-Fi|English", "imdb_rating": 8.4},
        {"movie_id": 9, "title": "Whiplash", "genres": "Drama|Music|English", "imdb_rating": 8.5},
        {"movie_id": 10, "title": "The Godfather", "genres": "Crime|Drama|English", "imdb_rating": 9.2},
        {"movie_id": 11, "title": "Toy Story", "genres": "Animation|Adventure|Comedy|English", "imdb_rating": 8.3},
        {"movie_id": 12, "title": "Mad Max: Fury Road", "genres": "Action|Adventure|Sci-Fi|English", "imdb_rating": 8.1},
        {"movie_id": 13, "title": "Joker", "genres": "Crime|Drama|Thriller|English", "imdb_rating": 8.4},
        {"movie_id": 14, "title": "Coco", "genres": "Animation|Adventure|Family|English", "imdb_rating": 8.4},
        {"movie_id": 15, "title": "Her", "genres": "Drama|Romance|Sci-Fi|English", "imdb_rating": 8.0},
        # Tamil
        {"movie_id": 16, "title": "Soorarai Pottru", "genres": "Drama|Biography|Tamil", "imdb_rating": 8.7},
        {"movie_id": 17, "title": "Jai Bhim", "genres": "Crime|Drama|Tamil", "imdb_rating": 8.9},
        {"movie_id": 18, "title": "Vikram (2022)", "genres": "Action|Thriller|Tamil", "imdb_rating": 8.3},
        {"movie_id": 19, "title": "Kaithi", "genres": "Action|Thriller|Tamil", "imdb_rating": 8.4},
        {"movie_id": 20, "title": "96", "genres": "Drama|Romance|Tamil", "imdb_rating": 8.6},
        {"movie_id": 21, "title": "Super Deluxe", "genres": "Drama|Thriller|Tamil", "imdb_rating": 8.1},
        {"movie_id": 22, "title": "Asuran", "genres": "Action|Drama|Tamil", "imdb_rating": 8.4},
        {"movie_id": 23, "title": "Master", "genres": "Action|Thriller|Tamil", "imdb_rating": 7.3},
        {"movie_id": 24, "title": "Vada Chennai", "genres": "Action|Crime|Drama|Tamil", "imdb_rating": 8.4},
        # Telugu
        {"movie_id": 25, "title": "Baahubali: The Beginning", "genres": "Action|Drama|Telugu", "imdb_rating": 8.0},
        {"movie_id": 26, "title": "Baahubali 2: The Conclusion", "genres": "Action|Drama|Telugu", "imdb_rating": 8.2},
        {"movie_id": 27, "title": "RRR", "genres": "Action|Drama|Telugu", "imdb_rating": 7.8},
        {"movie_id": 28, "title": "Mahanati", "genres": "Biography|Drama|Telugu", "imdb_rating": 8.2},
        {"movie_id": 29, "title": "Agent Sai Srinivasa Athreya", "genres": "Comedy|Mystery|Thriller|Telugu", "imdb_rating": 8.1},
        {"movie_id": 30, "title": "Ala Vaikunthapurramuloo", "genres": "Action|Drama|Musical|Telugu", "imdb_rating": 7.3},
        {"movie_id": 31, "title": "Jersey", "genres": "Drama|Sport|Telugu", "imdb_rating": 8.5},
        {"movie_id": 32, "title": "Eega", "genres": "Action|Fantasy|Thriller|Telugu", "imdb_rating": 7.7},
        {"movie_id": 33, "title": "Arjun Reddy", "genres": "Drama|Romance|Telugu", "imdb_rating": 8.0},
        {"movie_id": 34, "title": "Pushpa: The Rise", "genres": "Action|Crime|Drama|Telugu", "imdb_rating": 7.6},
        {"movie_id": 35, "title": "Pushpa 2: The Rule", "genres": "Action|Crime|Drama|Telugu", "imdb_rating": 7.8},
        {"movie_id": 36, "title": "KGF: Chapter 1", "genres": "Action|Crime|Drama|Telugu", "imdb_rating": 8.2},
        {"movie_id": 37, "title": "KGF: Chapter 2", "genres": "Action|Crime|Drama|Telugu", "imdb_rating": 8.0},
        {"movie_id": 38, "title": "Magadheera", "genres": "Action|Drama|Fantasy|Telugu", "imdb_rating": 7.8},
        {"movie_id": 39, "title": "Rangasthalam", "genres": "Action|Drama|Telugu", "imdb_rating": 8.2},
        {"movie_id": 40, "title": "Bharat Ane Nenu", "genres": "Action|Drama|Telugu", "imdb_rating": 7.4},
        {"movie_id": 41, "title": "Maharshi", "genres": "Action|Drama|Telugu", "imdb_rating": 7.6},
        {"movie_id": 42, "title": "Sarileru Neekevvaru", "genres": "Action|Comedy|Drama|Telugu", "imdb_rating": 7.2},
        {"movie_id": 43, "title": "Ala Vaikunthapurramuloo", "genres": "Action|Drama|Musical|Telugu", "imdb_rating": 7.3},
        {"movie_id": 44, "title": "Vakeel Saab", "genres": "Action|Drama|Telugu", "imdb_rating": 7.5},
        {"movie_id": 45, "title": "Khiladi", "genres": "Action|Comedy|Drama|Telugu", "imdb_rating": 7.1},
        {"movie_id": 46, "title": "Akhanda", "genres": "Action|Drama|Telugu", "imdb_rating": 7.3},
        {"movie_id": 47, "title": "Valimai", "genres": "Action|Crime|Drama|Telugu", "imdb_rating": 7.0},
        {"movie_id": 48, "title": "Beast", "genres": "Action|Comedy|Thriller|Telugu", "imdb_rating": 6.8},
        {"movie_id": 49, "title": "Radhe Shyam", "genres": "Drama|Romance|Sci-Fi|Telugu", "imdb_rating": 6.5},
        {"movie_id": 50, "title": "Acharya", "genres": "Action|Drama|Telugu", "imdb_rating": 6.9},
        {"movie_id": 51, "title": "Sarkaru Vaari Paata", "genres": "Action|Drama|Telugu", "imdb_rating": 6.7},
        {"movie_id": 52, "title": "Bheemla Nayak", "genres": "Action|Drama|Telugu", "imdb_rating": 7.4},
        {"movie_id": 53, "title": "F3: Fun and Frustration", "genres": "Comedy|Drama|Telugu", "imdb_rating": 6.8},
        {"movie_id": 54, "title": "Major", "genres": "Action|Drama|War|Telugu", "imdb_rating": 7.9},
        {"movie_id": 55, "title": "Sita Ramam", "genres": "Drama|Romance|Telugu", "imdb_rating": 8.3},
        {"movie_id": 56, "title": "Ante Sundaraniki", "genres": "Comedy|Drama|Romance|Telugu", "imdb_rating": 7.6},
        {"movie_id": 57, "title": "Virupaksha", "genres": "Horror|Mystery|Thriller|Telugu", "imdb_rating": 7.2},
        {"movie_id": 58, "title": "Dasara", "genres": "Action|Drama|Telugu", "imdb_rating": 7.1},
        {"movie_id": 59, "title": "Waltair Veerayya", "genres": "Action|Drama|Telugu", "imdb_rating": 6.9},
        {"movie_id": 60, "title": "Varisu", "genres": "Action|Drama|Telugu", "imdb_rating": 6.8},
    ]
    pd.DataFrame(demo_rows).to_csv(DATA_PATH, index=False)


def load_movies() -> pd.DataFrame:
    """Load movies with columns: movie_id, title, genres, imdb_rating.
    Creates a small demo dataset if missing.
    """
    _ensure_demo_dataset()
    df = pd.read_csv(DATA_PATH)
    df['genres'] = df['genres'].astype(str).str.replace('|', ',', regex=False)
    return df


def list_all_genres(df: pd.DataFrame) -> List[str]:
    all_genres = set()
    for genres_str in df['genres'].dropna().astype(str):
        for g in [g.strip() for g in genres_str.split(',') if g.strip()]:
            all_genres.add(g)
    return sorted(all_genres)
