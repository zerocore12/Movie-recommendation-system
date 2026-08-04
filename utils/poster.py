"""
Poster Fetching (TMDB API)
----------------------------
Fetches movie posters from The Movie Database (TMDB) using a title search.
Requires a free API key from https://www.themoviedb.org/settings/api

Set it as an environment variable before running:
    Windows (PowerShell):  $env:TMDB_API_KEY="your_key_here"
    Mac/Linux:              export TMDB_API_KEY="your_key_here"

If no key is set, or the request fails, a placeholder image is used instead
so the app never crashes due to a missing key.
"""

import os
import re
import requests

TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w342"
PLACEHOLDER_IMAGE = "https://placehold.co/342x513?text=No+Poster"

_cache = {}


def _clean_title(title: str) -> str:
    """Strips the trailing '(1995)' year and reorders 'Matrix, The' -> 'The Matrix'."""
    title = re.sub(r"\s*\(\d{4}\)\s*$", "", title).strip()
    match = re.match(r"^(.*),\s(The|A|An)$", title)
    if match:
        title = f"{match.group(2)} {match.group(1)}"
    return title


def get_poster_url(title: str) -> str:
    if title in _cache:
        return _cache[title]

    api_key = os.environ.get("TMDB_API_KEY")
    if not api_key:
        _cache[title] = PLACEHOLDER_IMAGE
        return PLACEHOLDER_IMAGE

    try:
        response = requests.get(
            TMDB_SEARCH_URL,
            params={"api_key": api_key, "query": _clean_title(title)},
            timeout=5,
        )
        response.raise_for_status()
        results = response.json().get("results", [])
        if results and results[0].get("poster_path"):
            url = TMDB_IMAGE_BASE + results[0]["poster_path"]
        else:
            url = PLACEHOLDER_IMAGE
    except Exception:
        url = PLACEHOLDER_IMAGE

    _cache[title] = url
    return url
