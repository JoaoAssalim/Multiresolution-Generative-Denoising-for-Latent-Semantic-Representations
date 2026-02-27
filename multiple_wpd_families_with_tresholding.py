import pywt
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model_names = [
    "ibm-granite/granite-embedding-small-english-r2",
    "BAAI/bge-small-en-v1.5",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
]

model_path = "nomic-ai/nomic-embed-text-v1.5"
model = SentenceTransformer(model_path, trust_remote_code=True)

input_queries = [
    'Hello, how are you doing?'
]

query_embeddings = model.encode(input_queries)
N = query_embeddings.shape[1]

print(f'shape: {N}')

noise_factor = 0.1 
noise = np.random.normal(loc=0.0, scale=noise_factor, size=query_embeddings.shape)
noisy_embeddings = query_embeddings + noise

sim_ruidoso_puro = cosine_similarity(query_embeddings, noisy_embeddings)[0][0]
print(f"Similaridade Ruidoso (Sem Filtro): {sim_ruidoso_puro}")


for filter in ['coif1', 'coif2', 'coif4', 'coif8', 'sym2', 'sym4', 'sym8', 'db1', 'db2', 'db4', 'db8']:
    print(filter)
    wave = pywt.WaveletPacket(noisy_embeddings, filter, mode='periodization')
    last_detail_coef = wave.get_leaf_nodes(True)[-1]


    HH1_MEDIAN = np.median(np.abs(last_detail_coef.data))
    sigma = HH1_MEDIAN / 0.6745

    fator = 0.1
    threshold = sigma * np.sqrt(2 * np.log(N)) * fator

    leaf_nodes = wave.get_leaf_nodes(True)
    for node in leaf_nodes:
        # node.data = pywt.threshold(node.data, threshold, mode='soft')
        node.data = pywt.threshold(node.data, threshold, mode='hard')


    wave.reconstruct(True)
    reconstructed_embeddings = wave.data


    mse = np.mean((query_embeddings - reconstructed_embeddings)**2)
    print(f"MSE de Reconstrução: {mse}")

    sim = cosine_similarity(query_embeddings, reconstructed_embeddings)
    print(f"Similaridade de Cosseno: {sim[0][0]}")    

    print()