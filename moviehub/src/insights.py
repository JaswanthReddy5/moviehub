from typing import List
import pandas as pd
import plotly.express as px


def rating_distribution(df: pd.DataFrame):
    return px.histogram(df, x='imdb_rating', nbins=20, title='IMDB Rating Distribution')


def genre_breakdown(df: pd.DataFrame):
    exploded = df.assign(genre=df['genres'].str.split(',')).explode('genre')
    exploded['genre'] = exploded['genre'].str.strip()
    counts = exploded['genre'].value_counts().reset_index()
    counts.columns = ['genre', 'count']
    return px.bar(counts, x='genre', y='count', title='Genre Breakdown')


def top_movies(df: pd.DataFrame, n: int = 10):
    top_df = df.sort_values('imdb_rating', ascending=False).head(n)
    return px.bar(top_df, x='title', y='imdb_rating', title=f'Top {n} Movies by IMDB Rating')
