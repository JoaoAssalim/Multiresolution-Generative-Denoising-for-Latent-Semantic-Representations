import pywt
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model_path = "ibm-granite/granite-embedding-small-english-r2"
model = SentenceTransformer(model_path)

input_queries = [
    'Hello, how are you doing?'
]
query_embeddings = model.encode(input_queries)
N = query_embeddings.shape[1]

noise_factor = 0.1 

noise = np.random.normal(loc=0.0, scale=noise_factor, size=query_embeddings.shape)

noisy_embeddings = query_embeddings + noise

wave = pywt.WaveletPacket(noisy_embeddings, 'coif1', mode='periodization')

last_detail_coef = wave.get_level(3, 'natural')[-1]


HH1_MEDIAN = np.median(np.abs(last_detail_coef.data))
sigma = HH1_MEDIAN / 0.6745

fator = 0.1
threshold = sigma * np.sqrt(2 * np.log(N)) * fator

leaf_nodes = wave.get_leaf_nodes(True)
for node in leaf_nodes:

    print(f"Leaf node path: {node.path}, Level: {node.level}, Data: {len(node.data[0])}")
    node.data = pywt.threshold(node.data, threshold, mode='soft')


wave.reconstruct(True)
reconstructed_embeddings = wave.data


mse = np.mean((query_embeddings - reconstructed_embeddings)**2)
print(f"MSE de Reconstrução: {mse}")

sim = cosine_similarity(query_embeddings, reconstructed_embeddings)
print(f"Similaridade de Cosseno: {sim[0][0]}")