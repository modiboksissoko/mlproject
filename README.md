# Math Score : prédiction de la note en mathématiques

Application web Flask qui estime la note en mathématiques d'un étudiant (sur 100) à partir de son profil et de ses notes de lecture et d'écriture. Le projet couvre toute la chaîne : analyse exploratoire, pipeline d'entraînement, sélection du meilleur modèle et déploiement dans une application web.

Les données proviennent du jeu _Students Performance in Exams_ (Kaggle). Elles sont **fictives** et servent uniquement à un projet pédagogique : les prédictions ne s'appliquent à aucune population réelle.

## Fonctionnalités

- Page d'accueil présentant le projet
- Formulaire de saisie avec des listes de choix validées
- Prédiction affichée à côté du formulaire
- Pipeline d'entraînement modulaire (ingestion, transformation, entraînement)
- Comparaison de 8 modèles de régression et sauvegarde automatique du meilleur
- Gestion des erreurs personnalisée et journalisation (logs)

## Données d'entrée

| Variable                      | Valeurs possibles                                                                                               |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `gender`                      | `male`, `female`                                                                                                |
| `race_ethnicity`              | `group A` à `group E`                                                                                           |
| `parental_level_of_education` | `some high school`, `high school`, `some college`, `associate's degree`, `bachelor's degree`, `master's degree` |
| `lunch`                       | `standard`, `free/reduced`                                                                                      |
| `test_preparation_course`     | `none`, `completed`                                                                                             |
| `reading_score`               | entier de 0 à 100                                                                                               |
| `writing_score`               | entier de 0 à 100                                                                                               |

La variable prédite est `math_score`.

## Structure du projet

```
.
├── app.py                          # Application Flask et routes
├── setup.py                        # Installation du projet comme package
├── requirement.txt                 # Dépendances Python
├── README.md
├── data/
│   ├── raw.csv                     # Données complètes
│   ├── train.csv                   # Jeu d'entraînement (80 %)
│   ├── test.csv                    # Jeu de test (20 %)
│   ├── preprocessor.pkl            # Préprocesseur sauvegardé
│   └── model.pkl                   # Meilleur modèle sauvegardé
├── notebook/
│   ├── notebook.ipynb              # Analyse exploratoire (EDA)
│   └── data/                       # Données source du notebook
├── logs/                           # Fichiers de logs
├── templates/
│   ├── home.html                   # Page d'accueil
│   └── predict.html                # Formulaire et résultat
└── src/
    ├── __init__.py
    ├── exception.py                # Exception personnalisée
    ├── logger.py                   # Configuration des logs
    ├── utils.py                    # Sauvegarde, chargement et évaluation des modèles
    ├── components/
    │   ├── data_ingestion.py       # Lecture des données et séparation train/test
    │   ├── data_transformation.py  # Construction et application du préprocesseur
    │   └── model_trainer.py        # Entraînement et sélection du meilleur modèle
    └── pipeline/
        └── predict_pipeline.py     # CustomData et PredictPipeline (prédiction)
```

## Fonctionnement

### Entraînement

Le pipeline d'entraînement s'exécute en trois étapes enchaînées :

1. **Ingestion** (`data_ingestion.py`) : lecture du fichier source, séparation en jeu d'entraînement (80 %) et de test (20 %, `random_state=42`), puis sauvegarde dans `data/`.
2. **Transformation** (`data_transformation.py`) : construction d'un `ColumnTransformer` qui applique
   - aux variables numériques : imputation par la médiane, puis `StandardScaler` ;
   - aux variables catégorielles : imputation par la valeur la plus fréquente, puis `OneHotEncoder`.

   Le préprocesseur est ajusté sur le jeu d'entraînement uniquement, puis appliqué au jeu de test, ce qui évite toute fuite de données. Il est sauvegardé dans `data/preprocessor.pkl`.

3. **Entraînement** (`model_trainer.py`) : huit modèles de régression sont comparés avec recherche d'hyperparamètres, évalués par le score R² sur le jeu de test.

   | Modèle            |
   | ----------------- |
   | Linear Regression |
   | Decision Tree     |
   | Random Forest     |
   | Gradient Boosting |
   | AdaBoost          |
   | K-Neighbors       |
   | XGBoost           |
   | CatBoost          |

   Le meilleur modèle est sauvegardé dans `data/model.pkl`. Si son R² est inférieur à 0,6, une erreur est levée.

### Prédiction

1. L'utilisateur remplit le formulaire sur `/predictions`.
2. Flask récupère les champs et construit un objet `CustomData`.
3. `CustomData` les transforme en `DataFrame` pandas d'une ligne.
4. `PredictPipeline` charge `preprocessor.pkl` et `model.pkl`, applique le préprocesseur, puis le modèle.
5. Le score estimé est renvoyé à `predict.html` et affiché.

## Technologies

- Python 3
- Flask
- pandas, NumPy
- scikit-learn, XGBoost, CatBoost
- matplotlib, seaborn (analyse exploratoire)

## Installation

```bash
git clone <url-du-depot>
cd <nom-du-dossier>

python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac et Linux

pip install -r requirement.txt
```

## Utilisation

### Lancer l'application

```bash
python app.py
```

L'application est disponible sur `http://localhost:5000`.

| Route          | Rôle                                               |
| -------------- | -------------------------------------------------- |
| `/`            | Page d'accueil                                     |
| `/predictions` | Formulaire (GET) et calcul de la prédiction (POST) |

## Analyse exploratoire

Le dossier `notebook/` contient l'analyse exploratoire des données (EDA) réalisée avant l'entraînement : qualité des données, distribution des variables, relations entre les notes et influence des variables catégorielles.

## Auteur

**Modibo Khane Sissoko**

[LinkedIn](https://www.linkedin.com/in/modibo-sissoko/)
