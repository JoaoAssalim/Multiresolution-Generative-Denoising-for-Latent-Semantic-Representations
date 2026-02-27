from sentence_transformers import SentenceTransformer
import pywt
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

model_path = "ibm-granite/granite-embedding-small-english-r2"
model = SentenceTransformer(model_path)

input_queries = [
    'Hello, how are you doing?'
]
query_embeddings = model.encode(input_queries)


wave = pywt.WaveletPacket(query_embeddings, 'coif1')

print(wave.level)
print(len(wave.data), len(wave.data[0]))

leaf_nodes = wave.get_leaf_nodes(True)
for node in leaf_nodes:
    print(f"Leaf node path: {node.path}, Level: {node.level}, Data: {len(node.data[0])}")

print()

leaf_nodes = wave.get_level(3)
for node in leaf_nodes:
    print(f"Leaf node path: {node.path}, Level: {node.level}, Data: {len(node.data[0])}")

# wave['ddd'].data = np.zeros_like(wave['ddd'].data)

wave.reconstruct(True)
print(len(wave.data), len(wave.data[0]))

reconstructed_embeddings = wave.data


mse = np.mean((query_embeddings - reconstructed_embeddings)**2)
print(f"MSE de Reconstrução: {mse}")

sim = cosine_similarity(query_embeddings, reconstructed_embeddings)
print(f"Similaridade de Cosseno: {sim[0][0]}")