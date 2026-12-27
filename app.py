import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re 

df = pd.read_csv('netflix_data.csv')
df['text'] = df['type'].fillna('') +' ' +df['title'].fillna('') +' ' + df['director'].fillna('') +' ' +df['cast'].fillna('') +' ' +df['country'].fillna('') +' '+df['listed_in'].fillna('') +' ' +df['description']

df['clean_text'] = df['text'].str.lower()

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words='english'
)

tfidf_matrix = tfidf.fit_transform(df['clean_text'])

similarity_matrix = cosine_similarity(tfidf_matrix)

def recommend(item_name, top_n=5):

    matches = df[df['clean_text'].str.contains(item_name, case=False, na=False)]

    if not matches.empty:
        index = matches.index[0]
        print(index)
    else:
        return []
    
    scores = list(enumerate(similarity_matrix[index]))
    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )
    scores = scores[1:top_n+1]
    recommendations = []

    for i, score in scores:
        recommendations.append({
            'Item': df.iloc[i]['title'],
            'Similarity Score': round(score, 3)
        })

    return pd.DataFrame(recommendations)

st.title("Movie Recommendation System")

st.write(
    "Select a movie/show to find similar movies/shows "
    "using TF-IDF and Cosine Similarity."
)

selected_item = st.selectbox(
    "Select an Item",
    df['title'].tolist()
)

if st.button("Generate Recommendations"):

    result = recommend(selected_item, top_n=5)

    st.subheader("Recommended Items")

    st.dataframe(
        result,
        use_container_width=True
    )
