# Prédiction du trafic et détection de congestion (I-94)



    pip install -r requirements.txt
    python traffic.py      # nettoyage, EDA, modèles, évaluation
    python streaming.py    # simulation en continu (après traffic.py)

Le jeu de données est téléchargé dans data/. Sans accès réseau, y placer
Metro_Interstate_Traffic_Volume.csv.gz (dépôt UCI, identifiant 492).

Sorties : results/metrics.json, results/statistiques.csv, figures PNG,
results/streaming.json, modèle dans models/.
