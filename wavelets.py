import pywt
import pywt.data
import numpy as np
import matplotlib.pyplot as plt

LEVEL=5
IMG_COUNT=4

img = pywt.data.camera()
noisy_img = img + 30 * np.random.randn(*img.shape)
N = noisy_img.size

fig = plt.figure(figsize=(12, 3))

def plot_img(pos, fig, title, img):
    ax = fig.add_subplot(1, IMG_COUNT, pos)
    ax.imshow(img, interpolation="nearest", cmap=plt.cm.gray)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

coeffs = pywt.wavedec2(noisy_img, 'db4', level=LEVEL)
coeffs_filtrados = [coeffs[0]]

HH1_MEDIAN = np.median(np.abs(coeffs[-1][2]))
sigma = HH1_MEDIAN / 0.6745

fator = 0.5
threshold = sigma * np.sqrt(2 * np.log(N)) * fator

for i in range(1, len(coeffs)):
    detalhes_nivel_i = coeffs[i]

    if i < len(coeffs) - 2:
        
        H_limpo = pywt.threshold(detalhes_nivel_i[0], threshold, mode='soft')
        V_limpo = pywt.threshold(detalhes_nivel_i[1], threshold, mode='soft')
        D_limpo = pywt.threshold(detalhes_nivel_i[2], threshold, mode='soft')
    
        coeffs_filtrados.append((H_limpo, V_limpo, D_limpo))
    else:
        coeffs_filtrados.append(detalhes_nivel_i)

# coef_limpo = pywt.threshold(coeffs, threshold, mode='soft')

imagem_final = pywt.waverec2(coeffs_filtrados, 'db4')
ruido_removido = noisy_img - imagem_final
# print(threshold)

plot_img(1, fig, "Original", img)
plot_img(2, fig, "Original com Ruido", noisy_img)
plot_img(3, fig, "Final", imagem_final)
plot_img(4, fig, "Ruído Extraído", ruido_removido)
fig.tight_layout()
plt.show()