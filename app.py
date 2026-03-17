from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

data = [
    "romantic Kannada song",
    "mass action movie",
    "sad breakup song",
    "college life comedy",
    "love failure dialogue"
]

vectorizer = TfidfVectorizer()
vectors = vectorizer.fit_transform(data)

def search(query):
    query_vec = vectorizer.transform([query])
    similarity = cosine_similarity(query_vec, vectors)
    index = similarity.argmax()
    score = similarity[0][index]
    return data[index], score

while True:
    q = input("Search: ")
    result, score = search(q)
    print("Result:", result)
    print("Confidence:", score)
