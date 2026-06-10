from ollama import Client
from sklearn.metrics.pairwise import cosine_similarity

client = Client(host="http://localhost:11434")

sentence1 = "I love Java programming"
sentence2 = "Java is my favorite language"

embedding1 = client.embeddings(
    model="nomic-embed-text",
    prompt=sentence1
)["embedding"]

embedding2 = client.embeddings(
    model="nomic-embed-text",
    prompt=sentence2
)["embedding"]

score = cosine_similarity([embedding1], [embedding2])[0][0]

print("Similarity:", score)