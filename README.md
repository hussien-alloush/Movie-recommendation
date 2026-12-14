
# 🎬 Movie Recommendation System

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)
![MovieLens](https://img.shields.io/badge/Dataset-MovieLens-blue)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

## 📌 Project Overview

A machine learning-based Movie Recommendation System designed to explore and compare different recommendation techniques using the MovieLens dataset.

The project demonstrates an end-to-end machine learning workflow, including exploratory data analysis, data preprocessing, feature extraction, similarity computation, and personalized recommendation generation.

By combining user interaction data with movie metadata, the system explores how recommendation algorithms can identify relevant movies based on audience behavior, content similarities, and individual preferences.

---

## 📑 Table of Contents

- [Key Features](#-key-features)
- [Dataset](#-dataset)
- [System Architecture](#-system-architecture)
- [Machine Learning Methodology](#-machine-learning-methodology)
- [Technology Stack](#-technology-stack)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Example Results](#-example-results)
- [Function Reference](#-function-reference)
- [Author](#-author)

---

## 🚀 Key Features

- **Collaborative Filtering:** Movie recommendations based on user rating patterns using K-Nearest Neighbors (KNN).

- **Content-Based Filtering:** Movie similarity analysis using TF-IDF vectorization and cosine similarity.

- **Personalized Recommendations:** Tailored movie suggestions based on individual user rating histories.

- **Exploratory Data Analysis:** Analysis of movie ratings, user interactions, and rating distributions.

- **Data Preprocessing:** Filtering low-interaction users and movies to reduce noise.

- **Sparse Matrix Optimization:** Memory-efficient representation of high-dimensional user-movie interactions.

- **Feature Engineering:** Extraction of meaningful textual features from movie titles and genres.

- **Model Comparison:** Side-by-side comparison of recommendation approaches.

---

## 📊 Dataset

The project uses the **MovieLens latest-small dataset**, provided by GroupLens Research at the University of Minnesota.

### Dataset Statistics

| Metric | Value |
|--------|------:|
| Total Movies | 9,742 |
| Total Ratings | 100,836 |
| Unique Users | 610 |
| Rated Movies | 9,724 |
| User-Generated Tag Records | 3,683 |
| Rating Scale | 0.5 – 5.0 |

### Dataset Structure

| File | Description |
|------|-------------|
| `movies.csv` | Movie IDs, titles, and genres |
| `ratings.csv` | User IDs, movie IDs, ratings, and timestamps |
| `tags.csv` | User-generated movie tags |

The dataset is included in the repository under the `data/` directory.

User-generated tags are loaded for exploration but are not currently used by the recommendation models.

**Official Dataset:**  
https://grouplens.org/datasets/movielens/

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[MovieLens Dataset] --> B[Data Loading]
    B --> C[Exploratory Data Analysis]
    C --> D[Data Preprocessing]

    D --> E[User Rating Matrix]
    D --> F[Movie Metadata]

    E --> G[Interaction Filtering]
    G --> H[CSR Sparse Matrix]
    H --> I[KNN Model]
    I --> J[Collaborative Filtering]

    F --> K[TF-IDF Vectorization]
    K --> L[Cosine Similarity]
    L --> M[Content-Based Filtering]

    L --> N[Rating-Weighted User Profile]
    N --> O[Personalized Recommendations]

    J --> P[Recommendation Comparison]
    M --> P
```

---

## 🧠 Machine Learning Methodology

The recommendation system implements three different approaches.

| Approach | Algorithm | Recommendation Source |
|----------|-----------|-----------------------|
| Collaborative Filtering | KNN + Cosine Distance | User rating patterns |
| Content-Based Filtering | TF-IDF + Cosine Similarity | Movie titles and genres |
| Personalized Filtering | Rating-Weighted Similarity | Individual user preferences |

### 01 — Collaborative Filtering

Collaborative filtering identifies similar movies by analyzing user rating behavior.

Instead of relying on movie characteristics, it identifies relationships between movies based on how users interact with them.

#### Implementation Workflow

1. Construct a movie-user interaction matrix.
2. Replace missing ratings with zero.
3. Filter low-interaction users and movies.
4. Convert the interaction matrix into a sparse matrix.
5. Train the K-Nearest Neighbors model.
6. Retrieve the most similar movies.

#### Data Filtering

| Parameter | Threshold |
|-----------|-----------|
| Minimum Movie Rating Count | More than 10 |
| Minimum User Interaction Count | More than 50 |
| Movies After Filtering | 2,121 |
| Users After Filtering | 378 |

#### Model Implementation

```python
from sklearn.neighbors import NearestNeighbors

knn = NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_neighbors=20,
    n_jobs=-1
)

knn.fit(csr_data)
```

The model uses cosine distance to identify movies with similar user rating patterns.

Lower distance values indicate greater similarity.

---

### 02 — Content-Based Filtering

Content-based filtering recommends movies according to similarities in their characteristics, independently of user rating behavior.

Movie titles and genres are combined into a single textual representation and transformed into numerical feature vectors using TF-IDF.

#### Implementation Workflow

1. Extract movie titles and genres.
2. Combine textual features.
3. Apply TF-IDF vectorization.
4. Calculate cosine similarity.
5. Rank and retrieve similar movies.

#### Feature Extraction

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=3,
    stop_words="english"
)

tfidf_matrix = tfidf.fit_transform(
    mv["combined_text"]
)
```

#### Feature Matrix

| Metric | Value |
|--------|------:|
| Movies | 9,742 |
| Extracted Features | 2,783 |
| N-gram Range | 1–2 |
| Similarity Metric | Cosine Similarity |

Cosine similarity measures the relationship between movie feature vectors.

Higher similarity scores indicate greater content similarity.

Unlike collaborative filtering, this approach can recommend movies that have not received user ratings.

---

### 03 — Personalized Recommendation System

The personalized recommendation approach generates movie suggestions based on an individual user's rating history.

A user-specific preference profile is constructed by weighting movie similarity vectors according to the ratings provided by the user.

#### Recommendation Workflow

1. Retrieve the user's rating history.
2. Identify the movies previously rated.
3. Retrieve their content similarity vectors.
4. Weight similarity scores using user ratings.
5. Aggregate scores into a personalized preference profile.
6. Exclude previously rated movies.
7. Return the highest-ranked recommendations.

This approach gives greater influence to movies that received higher ratings from the user.

---

## 🛠️ Technology Stack

### Programming Language

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)

### Libraries and Frameworks

![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)

### Development Tools

![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computing |
| SciPy | Sparse matrix representation |
| Scikit-learn | Machine learning and similarity algorithms |
| Matplotlib | Data visualization |
| Jupyter Notebook | Model development and experimentation |

---

## 📁 Project Structure

```text
Movie-recommendation/
│
├── data/
│   ├── movies.csv
│   ├── ratings.csv
│   └── tags.csv
│
├── movie_rec.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

### Prerequisites

- Python 3.11 or later
- Git
- pip
- Jupyter Notebook or JupyterLab

### Step 1 — Clone the Repository

```bash
git clone https://github.com/hussien-alloush/Movie-recommendation.git
```

```bash
cd Movie-recommendation
```

### Step 2 — Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment.

**Windows — PowerShell**

```powershell
venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4 — Install JupyterLab

```bash
python -m pip install jupyterlab
```

### Step 5 — Launch the Notebook

```bash
jupyter lab movie_rec.ipynb
```

Run the notebook cells in order to initialize the data pipeline and recommendation models.

---

## 💻 Usage

The following examples demonstrate the intended recommendation functions. Review the current limitations before running them.

### Collaborative Filtering

Generate movie recommendations using a movie title.

```python
get_movie_recommendations(
    "toy story",
    n_recommendations=10
)
```

### Content-Based Filtering

Find movies similar to a selected movie ID.

```python
get_similar_movies(
    movie_id=1,
    n=10
)
```

### Personalized Recommendations

Generate personalized recommendations for a specific user.

```python
user_recommendations(
    user_id=1,
    n=10
)
```

---

## 📈 Example Results

### Input Movie

**Toy Story (1995)**

### Collaborative Filtering Results

| Rank | Recommended Movie | Cosine Distance |
|-----:|-------------------|----------------:|
| 1 | Jurassic Park (1993) | 0.335 |
| 2 | Forrest Gump (1994) | 0.357 |
| 3 | Toy Story 2 (1999) | 0.372 |
| 4 | Star Wars: Episode IV (1977) | 0.381 |
| 5 | Shrek (2001) | 0.381 |

### Content-Based Filtering Results

| Rank | Recommended Movie | Similarity Score |
|-----:|-------------------|-----------------:|
| 1 | Toy Story 2 (1999) | 0.762 |
| 2 | Toy Story 3 (2010) | 0.703 |
| 3 | Antz (1998) | 0.530 |
| 4 | Moana (2016) | 0.528 |
| 5 | Balto (1995) | 0.490 |

### Recommendation Analysis

Collaborative filtering identifies movies with similar audience rating patterns, even when they belong to different genres.

Content-based filtering identifies movies with similar textual characteristics, including titles and genres.

These approaches demonstrate how different recommendation signals can produce different results for the same input.

> Results are taken from the original project documentation. Collaborative filtering results reflect a reported correction. These examples represent qualitative comparisons rather than formal model accuracy benchmarks.

---

## 📚 Function Reference

| Function | Description |
|----------|-------------|
| `get_movie_recommendations()` | Generates collaborative filtering recommendations |
| `get_similar_movies()` | Retrieves similar movies using content features |
| `user_recommendations()` | Generates personalized recommendations |
| `similarity_for()` | Computes movie similarity vectors |

---

## 🎯 Technical Concepts Demonstrated

- Recommendation Systems
- Unsupervised Machine Learning
- K-Nearest Neighbors
- Natural Language Processing Fundamentals
- TF-IDF Vectorization
- Cosine Similarity
- Cosine Distance
- Feature Engineering
- Exploratory Data Analysis
- Data Preprocessing
- Sparse Matrix Representation
- User Preference Modeling
- Similarity-Based Ranking

---

## 🙏 Acknowledgements

Special thanks to **GroupLens Research** at the University of Minnesota for providing the MovieLens dataset.

### Dataset Reference

Harper, F. M., & Konstan, J. A. (2015).

*The MovieLens Datasets: History and Context.*

ACM Transactions on Interactive Intelligent Systems.

https://doi.org/10.1145/2827872

Please refer to the official MovieLens dataset license for permitted usage.

---

## 👨‍💻 Author

**Hussien Alloush**

[![GitHub](https://img.shields.io/badge/GitHub-hussien--alloush-181717?style=for-the-badge&logo=github)](https://github.com/hussien-alloush)

**Project Repository:**

https://github.com/hussien-alloush/Movie-recommendation

---

<div align="center">

### ⭐ Support the Project

If you find this project useful or interesting, consider giving the repository a star.

Feedback, suggestions, and contributions are welcome.

**Built with Python, Machine Learning, and curiosity.**

</div>
