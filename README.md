🎬 Movie Recommendation System

A movie recommender built in a single Jupyter notebook on the MovieLens dataset. It covers both main recommendation methods and puts them next to each other:

Approach	Technique	Based on	Answers the question
Collaborative filtering	Item-based k-Nearest Neighbors (cosine distance)	What users rated	"People who liked this movie also liked…"
Content-based filtering	TF-IDF + cosine similarity	Movie genres and title	"Movies that look like this one…"
Personalized (content)	Rating-weighted similarity profile	One user's rating history	"What should user X watch next?"
📑 Table of Contents
Project Structure
Dataset
Requirements
Installation
Usage
How It Works
Setup and data loading
Item-based collaborative filtering (KNN)
Noise filtering
Sparse matrices
Fitting the KNN model
The collaborative recommender
Content-based filtering (TF-IDF)
Personalized content recommendations
Compare and combine
Example Output
Function Reference
Known Issues and Fixes
Roadmap
Acknowledgements
Author
📁 Project Structure
Movie-recommendation/
├── data/
│   ├── movies.csv        # 9,742 movies: movieId, title, genres
│   ├── ratings.csv       # 100,836 ratings: userId, movieId, rating, timestamp
│   └── tags.csv          # 3,683 user tags: userId, movieId, tag, timestamp
├── movie_rec.ipynb       # The full pipeline: EDA → KNN → TF-IDF → comparison
├── requirements.txt      # Pinned Python dependencies
├── .gitignore            # Ignores the local venv/ folder
└── README.md
📊 Dataset

The project uses the MovieLens "latest-small" dataset from GroupLens Research. It is already in data/, so you don't need to download anything.

File	Rows	Columns	Description
movies.csv	9,742	movieId, title, genres	Title includes the year, e.g. Toy Story (1995). Genres are pipe-separated, e.g. Adventure|Animation|Children
ratings.csv	100,836	userId, movieId, rating, timestamp	610 users, 9,724 rated movies. Ratings run from 0.5 to 5.0 in 0.5 steps. Timestamp is Unix seconds
tags.csv	3,683	userId, movieId, tag, timestamp	Free-text tags such as funny or will ferrell (loaded, not used by the models yet)

Every user in the dataset has rated at least 20 movies.

🧰 Requirements
Python 3.11+ (the pinned versions are recent: NumPy 2.5, pandas 3.1, scikit-learn 1.10)
A Jupyter environment: JupyterLab, Jupyter Notebook, or VS Code with the Jupyter extension

Main libraries:

Library	Used for
pandas	Loading the CSVs, pivoting, filtering
numpy	Numeric arrays and scoring
scipy	csr_matrix, a compressed sparse representation of the rating matrix
scikit-learn	NearestNeighbors, TfidfVectorizer, cosine_similarity
matplotlib	Plots of vote distributions
ipykernel	Running the notebook as a Jupyter kernel

ℹ️ requirements.txt is saved as UTF-16 (typical when it is made with pip freeze > requirements.txt in Windows PowerShell). Recent pip versions read it fine. If your tools have trouble, see Known Issues.

⚙️ Installation

1. Clone the repository

bash
git clone https://github.com/hussien-alloush/Movie-recommendation.git
cd Movie-recommendation

2. Create and activate a virtual environment

bash
python -m venv venv

# Windows (PowerShell)
venv\Scripts\Activate.ps1

# macOS / Linux
source venv/bin/activate

3. Install the dependencies

bash
pip install -r requirements.txt

4. Install a notebook front end (requirements.txt has the kernel but not the UI)

bash
pip install jupyterlab
🚀 Usage

Start Jupyter from the project root, so that the relative path ./data resolves:

bash
jupyter lab movie_rec.ipynb

Then run all cells (Run → Run All Cells). After that you can call the recommenders from any new cell:

python
# Collaborative filtering: search by (partial) title
get_movie_recommendations("toy story", n_recommendations=10)

# Content-based: look up by movieId
get_similar_movies(1, n=10)          # 1 = Toy Story (1995)

# Personalized content-based: look up by userId
user_recommendations(1, n=10)

⚠️ Two of these functions have bugs in the current notebook. See Known Issues and Fixes before using them.

🧠 How It Works
0. Setup and data loading

The three CSVs are loaded from ./data with pandas and their shapes are printed to check them:

movies:  (9742, 3)
ratings: (100836, 4)
tags:    (3683, 4)
1. Item-based collaborative filtering (KNN)

The ratings are pivoted into a movie × user matrix: each row is a movie, each column a user, and each cell the rating that user gave. Missing ratings (the vast majority) are filled with 0.

python
final_dataset = ratings.pivot(index='movieId', columns='userId', values='rating')
final_dataset.fillna(0, inplace=True)

Each movie is now a vector of user ratings. Two movies count as similar when the same users rated them in a similar way.

2. Noise filtering

Movies with very few ratings, and users who rated very few movies, add noise and little signal. Two thresholds are chosen from scatter plots of the vote counts:

Filter	Threshold	Resulting shape
Keep movies rated by more than 10 users	nb_user_votes > 10	2,121 movies × 610 users
Keep users who rated more than 50 movies	nb_movies_votes > 50	2,121 movies × 378 users
3. Sparse matrices

Even after filtering, most cells are 0. A small example shows how sparsity is measured (1 − non-zero / total; the 3×5 sample is 73% empty). The filtered matrix is then converted to SciPy's Compressed Sparse Row format, which stores only the non-zero values:

python
csr_data = csr_matrix(final_dataset.values)
4. Fitting the KNN model
python
knn = NearestNeighbors(metric='cosine', algorithm='brute', n_neighbors=20, n_jobs=-1)
knn.fit(csr_data)
Cosine distance compares the pattern of ratings, not their size, so a movie with many ratings is not automatically "far" from one with fewer.
Brute-force search is used because tree-based indexes do not support the cosine metric on sparse input, and at 2,121 items it is fast anyway.
5. The collaborative recommender

get_movie_recommendations(movie_name, n_recommendations=10):

Finds the first title containing movie_name (case-insensitive).
Finds that movie's row in the filtered matrix.
Asks the KNN model for its n + 1 nearest neighbors (the closest is the movie itself, which is dropped).
Returns a DataFrame of Title and cosine Distance. Lower distance means more similar.
6. Content-based filtering (TF-IDF)

This approach ignores ratings and looks only at what a movie is. Each movie becomes a short text document:

"Adventure Animation Children Comedy Fantasy toy story (1995)"
   └──────────── genres ─────────────┘ └──── lower-case title ───┘

That text is turned into TF-IDF vectors:

python
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, stop_words='english')
tfidf_matrix = tfidf.fit_transform(mv['combined_text'])   # → (9742, 2783)
ngram_range=(1, 2) uses single words and two-word phrases (e.g. "toy story", "city 1998").
min_df=3 drops terms that appear in fewer than 3 movies.
stop_words='english' removes words like the, of, and.

get_similar_movies(movie_id, n=10) computes the cosine similarity between the chosen movie and all 9,742 movies, then returns the top n (excluding itself) with a similarity_score. Higher score means more similar. Unlike the KNN model, this works for every movie in the catalog, including ones with no ratings.

7. Personalized content recommendations

user_recommendations(user_id, n=10) builds a taste profile for one user:

For every movie the user rated, take its similarity row against all movies.
Weight each row by the user's rating (a 5★ movie counts more than a 2★ one).
Average the weighted rows into one score per movie.
Remove movies the user has already watched and return the top n.
8. Compare and combine

The last section runs both recommenders on the same title ('toy story') so you can compare them:

Collaborative results come from audience behavior. They can surface movies from other genres that the same people enjoyed.
Content-based results come from genre and title overlap. They are easy to explain and handle new or rarely rated movies, but stay close to the original movie (sequels, same genre mix).
🖥️ Example Output

Collaborative, get_movie_recommendations("toy story") (with the fix from Known Issues):

#	Title	Distance
1	Jurassic Park (1993)	0.335
2	Forrest Gump (1994)	0.357
3	Toy Story 2 (1999)	0.372
4	Star Wars: Episode IV - A New Hope (1977)	0.381
5	Shrek (2001)	0.381
6	Apollo 13 (1995)	0.385
7	Star Wars: Episode VI - Return of the Jedi (1983)	0.391
8	Pulp Fiction (1994)	0.398
9	Lion King, The (1994)	0.399
10	Groundhog Day (1993)	0.399

These are mostly popular mid-90s films that the same audience watched, even across genres. Compare that with the content-based list below.

Content-based, get_similar_movies(1, n=10) (similar to Toy Story (1995)):

movieId	title	similarity_score
3114	Toy Story 2 (1999)	0.762
78499	Toy Story 3 (2010)	0.703
2294	Antz (1998)	0.530
166461	Moana (2016)	0.528
13	Balto (1995)	0.490
243	Gordy (1995)	0.469
45074	Wild, The (2006)	0.469
65577	Tale of Despereaux, The (2008)	0.463
…	…	…

Content-based, get_similar_movies(3, n=10) (similar to Grumpier Old Men (1995)): Grumpy Old Men (1993), Old Men: Robbers (1971), No Country for Old Men (2007), Sabrina (1995), Clueless (1995), … The title words have a strong effect, which is why a thriller like No Country for Old Men appears.

📚 Function Reference
Function	Input	Output	Method
get_movie_recommendations(movie_name, n_recommendations=10)	Part of a title (string)	DataFrame: Title, Distance	KNN on the user-rating matrix
get_similar_movies(movie_id, n=10)	movieId (int)	DataFrame: movieId, title, similarity_score	TF-IDF cosine similarity
user_recommendations(user_id, n=10)	userId (int)	DataFrame: movieId, title, genres, score	Rating-weighted TF-IDF profile
similarity_for(idx)	Row index in mv	1-D array of similarities to every movie	Helper for the two content functions

🙏 Acknowledgements
Dataset: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19. https://doi.org/10.1145/2827872
MovieLens data is provided by GroupLens Research at the University of Minnesota and is for research and educational use. See their usage license for details.
👤 Author

Hussien Alloush · GitHub @hussien-alloush

If this project helped you, consider giving it a ⭐!
