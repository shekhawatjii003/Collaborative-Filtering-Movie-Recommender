# Movie Recommendation System | Collaborative Filtering

A movie recommender system built with **Collaborative Filtering**. The project learns latent feature representations for movies and users from historical ratings, then predicts how a user may rate movies they have not watched.

## Overview

This repository contains a hands-on implementation of a collaborative-filtering recommendation model using Python, NumPy, Pandas and TensorFlow.

The implementation:
- Uses a movie-rating matrix (`Y`) and an indicator matrix (`R`) to identify observed ratings.
- Learns movie feature vectors (`X`), user parameter vectors (`W`), and user bias values (`b`).
- Implements the collaborative-filtering cost function, including L2 regularization.
- Uses a TensorFlow training loop with `tf.GradientTape` and the Adam optimizer.
- Normalizes ratings, predicts user–movie ratings, and ranks unseen movies to generate recommendations.

> **Scope:** This is an educational notebook implementation using the supplied small MovieLens-derived dataset. It is not a production recommendation service.

## How Collaborative Filtering Works

The model estimates the rating of movie *i* by user *j* as:

\[
\hat{y}^{(i,j)} = \mathbf{x}^{(i)} \cdot \mathbf{w}^{(j)} + b^{(j)}
\]

Where:
- `X[i]` represents the learned feature vector for movie `i`.
- `W[j]` represents the learned preference vector for user `j`.
- `b[j]` is the bias for user `j`.

The objective minimizes squared prediction error over observed ratings and applies regularization to reduce overfitting. The notebook includes both a loop-based cost-function implementation and a vectorized TensorFlow-compatible implementation.

## Repository Structure

```text
Collaborative-Filtering-Movie-Recommender/
├── README.md
├── collaborative_filtering.ipynb
├── recsys_utils.py
├── requirements.txt
├── .gitignore
├── data/
│   ├── small_movies_X.csv
│   ├── small_movies_Y.csv
│   ├── small_movies_W.csv
│   ├── small_movies_b.csv
│   ├── small_movies_R.csv
│   └── small_movie_list.csv
└── images/
    └── (notebook diagrams and supporting images)
```

Keep `recsys_utils.py` and the `data/` directory at the repository root: the notebook utility functions use relative paths such as `./data/...`. Run Jupyter from the repository root so those paths resolve correctly.

## Dataset

The notebook describes its ratings data as derived from the **MovieLens ml-latest-small** dataset. The repository's CSV files provide the rating matrix, rating-indicator matrix, movie list, and supplied parameter matrices used by the exercise.

- Dataset source: [MovieLens](https://grouplens.org/datasets/movielens/)
- Dataset paper: F. Maxwell Harper and Joseph A. Konstan, “The MovieLens Datasets: History and Context,” *ACM Transactions on Interactive Intelligent Systems*, 2015. [https://doi.org/10.1145/2827872](https://doi.org/10.1145/2827872)

Please retain the dataset attribution and review the MovieLens terms of use before redistributing the data. If you prefer not to redistribute the CSV files, remove `data/` from the repository and add clear instructions for obtaining the dataset.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/Collaborative-Filtering-Movie-Recommender.git
cd Collaborative-Filtering-Movie-Recommender
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the notebook

```bash
jupyter notebook collaborative_filtering.ipynb
```

Run the notebook cells in order. The notebook imports `recsys_utils.py` and reads the CSV files from `data/`, so launch Jupyter with the repository root as the working directory.

## Personalize the Recommendations

The notebook contains a `my_ratings` array where example movie ratings are entered. Change those values to represent your own preferences:

- Ratings use the scale shown in the notebook (0.5 to 5).
- A value of `0` means that no rating has been supplied.
- Run the data preparation and training cells again.
- Review the predicted ratings and the highest-ranked movies that you have not already rated.

Movie indices correspond to rows in `data/small_movie_list.csv`; use that file to identify the correct movie index before editing ratings.

## Main Files

| File | Purpose |
|---|---|
| `collaborative_filtering.ipynb` | Walkthrough, cost-function implementation, training, predictions and recommendations |
| `recsys_utils.py` | Rating normalization and dataset-loading helper functions |
| `data/small_movies_Y.csv` | User–movie ratings matrix |
| `data/small_movies_R.csv` | Indicator matrix for observed ratings |
| `data/small_movie_list.csv` | Movie titles and their dataset indices |
| `data/small_movies_X.csv`, `small_movies_W.csv`, `small_movies_b.csv` | Supplied movie/user parameters and bias values |

## Concepts Demonstrated

- Collaborative filtering
- Latent-factor / matrix-factorization-style recommendation
- Cost function and L2 regularization
- Vectorization with NumPy and TensorFlow
- Rating normalization
- Gradient-based optimization
- Personalized rating prediction and ranking

## Acknowledgements

This project is based on a collaborative-filtering practice lab and uses a dataset derived from MovieLens. Please preserve the original educational material's attribution and comply with the applicable dataset and course-material terms. Add your own explanation, experiments, and changes clearly so readers can distinguish your work from the original lab material.
