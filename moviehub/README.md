# AI Movie Hub (Python)

A pure-Python project for movie recommendation insights built with Streamlit. It uses IMDB-style ratings, genres, and user preferences to provide smart search, recommendations, and analysis.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Features
- Smart fuzzy search over titles with typo tolerance
- Content-based recommendations by genres and ratings
- Simple user-preference blending and hybrid ranking
- Interactive analysis: rating distribution, genre breakdown, top movies

## Data
If `data/movies.csv` is missing, the app auto-generates a small demo dataset. You can drop your own CSV at `data/movies.csv` with columns:
- `movie_id` (int/str)
- `title` (str)
- `genres` (pipe- or comma-separated, e.g., "Action|Adventure")
- `imdb_rating` (float 0-10)

## Structure
```
app.py
src/
  data_loader.py
  recommenders.py
  insights.py
data/
  movies.csv (optional)
```

## Notes
- Everything is implemented in Python.
- Replace the demo dataset with your data to get real insights.
