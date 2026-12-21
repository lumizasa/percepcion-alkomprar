"""Busca los ids oficiales de la app en Google Play para configurar el recolector.

    python scripts/find_app_ids.py Alkomprar
"""

import sys

from google_play_scraper import search

term = sys.argv[1] if len(sys.argv) > 1 else "Alkomprar"
for r in search(term, lang="es", country="co", n_hits=10):
    print(f"{r['appId']:<45} {r['title']:<40} {r.get('developer')}  score={r.get('score')}")
