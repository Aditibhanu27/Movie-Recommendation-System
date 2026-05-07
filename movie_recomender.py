import pandas as pd
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies_df = pd.read_csv(r"C:\Users\KIIT\movie recomendation\dataset\tmdb_5000_movies.csv")
credits_df = pd.read_csv(r"C:\Users\KIIT\movie recomendation\dataset\tmdb_5000_credits.csv")

movies_df = movies_df.merge(credits_df, left_on='id', right_on='movie_id')

for col in ['genres', 'keywords', 'cast', 'crew', 'overview']:
    movies_df[col] = movies_df[col].fillna('')

def get_director(crew_str):
    crew = ast.literal_eval(crew_str)
    for member in crew:
        if member['job'] == 'Director':
            return member['name']
    return ''

movies_df['director'] = movies_df['crew'].apply(get_director)

def combine_tags(row):
    genres = ' '.join([d['name'] for d in ast.literal_eval(row['genres'])]) if row['genres'] else ''
    keywords = ' '.join([d['name'] for d in ast.literal_eval(row['keywords'])]) if row['keywords'] else ''
    cast = ' '.join([d['name'] for d in ast.literal_eval(row['cast'])[:5]]) if row['cast'] else ''
    director = row['director']
    overview = row['overview']
    return genres + ' ' + keywords + ' ' + cast + ' ' + director + ' ' + overview

movies_df['tags'] = movies_df.apply(combine_tags, axis=1)

cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies_df['tags']).toarray()

similarity = cosine_similarity(vectors)

def recommend(movie):
    movie = movie.lower()
    # Use 'title_x' if that's the correct column name after merge
    if movie not in movies_df['title_x'].str.lower().values:
        print("Movie not found in dataset")
        return
    movie_index = movies_df[movies_df['title_x'].str.lower() == movie].index[0]
    distances = similarity[movie_index]
    movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]

    for i in movies_list:
        print(movies_df.iloc[i[0]]['title_x'])
    

movie_name = input("Enter movie name: ")
recommend(movie_name)
