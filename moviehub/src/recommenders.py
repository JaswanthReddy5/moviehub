from typing import List, Dict, Optional
import pandas as pd
import numpy as np
from rapidfuzz import process, fuzz


def normalize_title(s: str) -> str:
    return (s or "").strip()


def fuzzy_search_titles(df: pd.DataFrame, query: str, limit: int = 10) -> pd.DataFrame:
    if not query:
        return df.head(0)
    
    query_lower = query.lower().strip()
    
    # Special handling for language searches
    if query_lower in ['telugu', 'telugu movies', 'telugu film']:
        return df[df['genres'].str.contains('Telugu', case=False, na=False)].head(limit)
    elif query_lower in ['tamil', 'tamil movies', 'tamil film']:
        return df[df['genres'].str.contains('Tamil', case=False, na=False)].head(limit)
    elif query_lower in ['english', 'english movies', 'english film']:
        return df[df['genres'].str.contains('English', case=False, na=False)].head(limit)
    elif query_lower in ['korean', 'korean movies', 'korean film']:
        return df[df['genres'].str.contains('Korean', case=False, na=False)].head(limit)
    elif query_lower in ['japanese', 'japanese movies', 'japanese film']:
        return df[df['genres'].str.contains('Japanese', case=False, na=False)].head(limit)
    
    # Genre-based searches
    genre_mappings = {
        'horror': ['horror', 'thriller'],
        'horror movies': ['horror', 'thriller'],
        'horror film': ['horror', 'thriller'],
        'scary movies': ['horror', 'thriller'],
        'love': ['romance', 'drama'],
        'love movies': ['romance', 'drama'],
        'romance': ['romance', 'drama'],
        'romantic': ['romance', 'drama'],
        'romantic movies': ['romance', 'drama'],
        'action': ['action'],
        'action movies': ['action'],
        'action film': ['action'],
        'comedy': ['comedy'],
        'comedy movies': ['comedy'],
        'funny movies': ['comedy'],
        'drama': ['drama'],
        'drama movies': ['drama'],
        'dramatic': ['drama'],
        'sci-fi': ['sci-fi', 'science fiction'],
        'science fiction': ['sci-fi', 'science fiction'],
        'sci fi': ['sci-fi', 'science fiction'],
        'fantasy': ['fantasy'],
        'fantasy movies': ['fantasy'],
        'adventure': ['adventure'],
        'adventure movies': ['adventure'],
        'thriller': ['thriller'],
        'thriller movies': ['thriller'],
        'suspense': ['thriller'],
        'crime': ['crime'],
        'crime movies': ['crime'],
        'mystery': ['mystery'],
        'mystery movies': ['mystery'],
        'animation': ['animation'],
        'animated': ['animation'],
        'cartoon': ['animation'],
        'family': ['family'],
        'family movies': ['family'],
        'kids': ['family', 'animation'],
        'children': ['family', 'animation'],
        'musical': ['musical', 'music'],
        'music': ['musical', 'music'],
        'biography': ['biography'],
        'biographical': ['biography'],
        'sport': ['sport'],
        'sports': ['sport'],
        'war': ['war'],
        'war movies': ['war'],
    }
    
    # Check for genre-based searches
    if query_lower in genre_mappings:
        genres_to_search = genre_mappings[query_lower]
        genre_filter = df['genres'].str.contains('|'.join(genres_to_search), case=False, na=False)
        results = df[genre_filter].sort_values('imdb_rating', ascending=False).head(limit)
        return results
    
    # Rating-based searches
    if query_lower in ['top rated', 'top rated movies', 'best movies', 'highest rated', 'high rated']:
        return df.sort_values('imdb_rating', ascending=False).head(limit)
    elif query_lower in ['low rated', 'worst movies', 'lowest rated']:
        return df.sort_values('imdb_rating', ascending=True).head(limit)
    elif query_lower in ['excellent movies', 'excellent', 'amazing movies']:
        return df[df['imdb_rating'] >= 8.5].sort_values('imdb_rating', ascending=False).head(limit)
    elif query_lower in ['good movies', 'good', 'decent movies']:
        return df[(df['imdb_rating'] >= 7.5) & (df['imdb_rating'] < 8.5)].sort_values('imdb_rating', ascending=False).head(limit)
    elif query_lower in ['average movies', 'average', 'okay movies']:
        return df[(df['imdb_rating'] >= 6.5) & (df['imdb_rating'] < 7.5)].sort_values('imdb_rating', ascending=False).head(limit)
    
    # Check for partial genre matches (e.g., "horror" in "horror movies")
    for genre_key, genre_list in genre_mappings.items():
        if any(word in query_lower for word in genre_key.split()):
            genre_filter = df['genres'].str.contains('|'.join(genre_list), case=False, na=False)
            results = df[genre_filter].sort_values('imdb_rating', ascending=False).head(limit)
            if not results.empty:
                return results
    
    titles = df['title'].astype(str).tolist()
    
    # Strategy 1: Exact match or starts with
    exact_matches = []
    for i, title in enumerate(titles):
        title_lower = title.lower().strip()
        if title_lower == query_lower or title_lower.startswith(query_lower):
            exact_matches.append((title, 100, i))
    
    if exact_matches:
        matched_titles = [t for t, score, idx in exact_matches]
        return df[df['title'].isin(matched_titles)].head(limit)
    
    # Strategy 2: Contains match
    contains_matches = []
    for i, title in enumerate(titles):
        title_lower = title.lower().strip()
        if query_lower in title_lower:
            contains_matches.append((title, 90, i))
    
    if contains_matches:
        matched_titles = [t for t, score, idx in contains_matches]
        return df[df['title'].isin(matched_titles)].head(limit)
    
    # Strategy 3: Fuzzy search as fallback
    results = process.extract(query, titles, scorer=fuzz.WRatio, limit=limit)
    matched_titles = [t for t, score, idx in results if score > 60]  # Only include decent matches
    return df[df['title'].isin(matched_titles)].head(limit)


def _genre_set(genres_str: str) -> set:
    return set([g.strip().lower() for g in str(genres_str).split(',') if g.strip()])


def content_similarity_score(movie_genres: str, target_genres: str) -> float:
    a = _genre_set(movie_genres)
    b = _genre_set(target_genres)
    if not a and not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def recommend_by_content(
    df: pd.DataFrame,
    seed_title: str,
    top_k: int = 10,
    rating_weight: float = 0.3,
) -> pd.DataFrame:
    if not seed_title:
        return df.sort_values('imdb_rating', ascending=False).head(top_k)
    seed_row = fuzzy_search_titles(df, seed_title, limit=1)
    if seed_row.empty:
        return df.sort_values('imdb_rating', ascending=False).head(top_k)
    seed_genres = seed_row.iloc[0]['genres']
    df = df.copy()
    df['sim'] = df['genres'].apply(lambda g: content_similarity_score(g, seed_genres))
    df['score'] = (1 - rating_weight) * df['sim'] + rating_weight * (df['imdb_rating'] / 10.0)
    recs = df.sort_values(['score', 'imdb_rating'], ascending=False)
    recs = recs[recs['title'] != seed_row.iloc[0]['title']]
    return recs.head(top_k).drop(columns=['sim'])


def recommend_by_preferences(
    df: pd.DataFrame,
    liked_genres: Optional[List[str]] = None,
    min_rating: float = 0.0,
    top_k: int = 10,
) -> pd.DataFrame:
    liked_genres = liked_genres or []
    liked_set = set([g.strip().lower() for g in liked_genres])
    def pref_score(row: pd.Series) -> float:
        gset = _genre_set(row['genres'])
        overlap = len(gset & liked_set)
        genre_score = overlap / max(1, len(liked_set)) if liked_set else 0.0
        return 0.6 * genre_score + 0.4 * (row['imdb_rating'] / 10.0)
    filt = df[df['imdb_rating'] >= min_rating].copy()
    filt['score'] = filt.apply(pref_score, axis=1)
    return filt.sort_values(['score', 'imdb_rating'], ascending=False).head(top_k)


def hybrid_recommend(
    df: pd.DataFrame,
    seed_title: Optional[str],
    liked_genres: Optional[List[str]],
    alpha: float = 0.5,
    top_k: int = 10,
) -> pd.DataFrame:
    cb = recommend_by_content(df, seed_title or "", top_k=len(df))
    pref = recommend_by_preferences(df, liked_genres or [], top_k=len(df))
    cb_scores: Dict[str, float] = {r['title']: r.get('score', 0.0) for _, r in cb.iterrows()}
    pref_scores: Dict[str, float] = {r['title']: r.get('score', 0.0) for _, r in pref.iterrows()}
    titles = df['title'].tolist()
    scores = []
    for t in titles:
        s = alpha * cb_scores.get(t, 0.0) + (1 - alpha) * pref_scores.get(t, 0.0)
        scores.append(s)
    ranked = df.copy()
    ranked['score'] = scores
    return ranked.sort_values(['score', 'imdb_rating'], ascending=False).head(top_k)
