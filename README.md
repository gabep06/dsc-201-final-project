# Star Power, Posters, and Buzz: What Predicts Box-Office Revenue?

**Dilan Kochhar & Gabe Pereira** · DSC 201 Final Project · The University of Tampa · Fall 2026

A comparative analysis of four machine learning regression models (Multiple Linear Regression, Random Forest, XGBoost, and Support Vector Regression), each evaluated with and without PCA, to find out which pre-release factors best predict a movie's US box-office revenue.

## Research questions

1. Which parts of making and marketing a movie best predict box-office revenue?
2. How does star power (the cast's and director's social media following) compare to the production budget?
3. Which model predicts best, and does dimensionality reduction with PCA help?

## Dataset

**IMDB 5000 Movie Dataset** (Kaggle): https://www.kaggle.com/datasets/carolzhangdc/imdb-5000-movie-dataset

- 5,043 movies and 28 variables before cleaning
- 2,896 US movies released 1980–2016 after cleaning, with 38 input features
- Target: US box-office gross revenue, modeled as `log(gross)`

The dataset is not included in this repository. Download `movie_metadata.csv` from the Kaggle link above.

## Methodology

**Cleaning and preprocessing**
- Removed duplicate movies (124 rows)
- Dropped movies missing gross or budget
- Kept only US films so budget and gross are both in US dollars (foreign budgets were recorded in local currencies)
- Kept films released from 1980 onward, since revenue is not adjusted for inflation
- Removed post-release columns (IMDb score, user votes, user reviews) to prevent data leakage
- Log-transformed the target and skewed inputs; encoded genres, content rating, and color as 0/1 columns

**Modeling**
- Modular `train_test_split(X, y, test_size=0.2, data_scaling=True, use_pca=False)` function; scaling and PCA (95% variance) are fit on the training data only, inside a pipeline
- Hyperparameters tuned with `RandomizedSearchCV` and 5-fold cross-validation
- The full experiment was repeated 10 times with different random seeds (80/20 splits)
- Evaluated with RMSE, MAPE, and R² on the training and test sets

## Key results

Average test performance across 10 replications:

| Model | R² without PCA | R² with PCA | RMSE without PCA |
|---|---|---|---|
| **SVR** | **0.556** | 0.501 | **$46.8M** |
| XGBoost | 0.553 | 0.405 | $47.1M |
| Random Forest | 0.512 | 0.348 | $49.2M |
| Linear Regression | 0.448 | −0.015 | $52.2M |

- **SVR and XGBoost performed best** and were essentially tied, explaining about 56% of the variation in revenue.
- **PCA made every model worse**, because it blended the strongest predictors with weak ones.
- **Most important features** (permutation importance): critic reviews, production budget, release year, cast total Facebook likes, and lead actor Facebook likes.
- **Social media buzz barely mattered:** the movie's own Facebook page likes and the number of faces on the poster had almost no effect.

## Repository contents

| File | Description |
|---|---|
| `Final_Project.ipynb` | Full notebook: background, cleaning, modeling, results, feature importance, limitations, and ethics |
| `Star_Power_Box_Office.pdf` | Presentation slides |
| `requirements.txt` | Python packages used |

## How to run

1. Download `movie_metadata.csv` from Kaggle.
2. Open `Final_Project.ipynb` in Google Colab (or Jupyter) and update `data_path` to the CSV's location.
3. Install dependencies if needed: `pip install -r requirements.txt`
4. Run all cells. The 10-replication experiment takes roughly 45–60 minutes on Colab's free CPU.

## Limitations

The data is limited to US films from 1980–2016, revenue is not adjusted for inflation, and Facebook likes were collected around 2016 rather than at each film's release. See the notebook for the full discussion of limitations, ethical considerations, and future work.
