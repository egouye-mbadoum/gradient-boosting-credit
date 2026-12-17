# Gradient boosting et risque de crédit

Tableau d'analyse Streamlit de la partie pratique du TP de machine learning (ISSEA, ISE 2, 2026-2027).

## Lancer l'application

```bash
pip install -r requirements.txt
streamlit run app.py
```

Les modèles et les résultats lourds (validation croisée, importances) sont enregistrés dans `donnees/resultats.joblib` : l'application s'ouvre en deux à trois secondes. Pour tout recalculer, lancer `python modele.py` (une vingtaine de secondes). Si le fichier manque ou vient d'une autre version de scikit-learn, il est recalculé automatiquement au premier lancement.

## Contenu

| Fichier | Rôle |
|---|---|
| `app.py` | navigation et sections du tableau d'analyse (dix sections) |
| `modele.py` | codage des variables, découpage apprentissage / test, modèles, coûts et indicateurs |
| `innovations.py` | construction animée, chemin d'un dossier dans les arbres, motivation du refus et contre-propositions, compte de résultat |
| `boosting_maison.py` | gradient boosting écrit à la main (régression et classification) |
| `style.py` | mise en page et gabarit des graphiques |
| `donnees/credit_clients.csv` | les 2 000 crédits du TD1 |
| `donnees/resultats.joblib` | modèles ajustés et résultats précalculés |

## Choix de l'analyse

- Jeu de test : 20 % des crédits, stratifié, graine 42. Il ne sert qu'à l'évaluation finale.
- Réglage du gradient boosting par recherche sur grille (108 combinaisons, validation croisée à 5 blocs, AUROC) : taux 0,02, 400 arbres de profondeur 2, 30 clients minimum par feuille, sous-échantillonnage 0,8.
- Coûts du TD1 : 500 kFCFA pour un défaut accordé, 100 kFCFA pour un bon client refusé. Le seuil de refus est choisi sur les prédictions de validation croisée.
- Règle du comité : refus si le taux d'endettement dépasse 40 % ou si le client a eu au moins deux incidents de paiement.

Auteurs : BANHORO Bayo Donald, EGOUYE Mbadoum, MENDRIKA Miranto And'ria, LIMA Christin, DUVACEL.
Enseignant : M. Cedrick DONFACK.
