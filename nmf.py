"""
Negatif Olmayan Matris Ayrıştırması (NMF) - yalnızca NumPy ile
X (400 x 4096) ~ W (400 x k) @ H (k x 4096)
H'nin satırları temel desenler, W'nin satırları her yüzün bu desenlerden ne kadar içerdiği.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_olivetti_faces

EPS = 1e-10  # sıfıra bölmeyi önler


def veri_yukle():
    X = fetch_olivetti_faces().data.astype(float)  # 400 yüz, her biri 64x64 = 4096 piksel
    return (X - X.min()) / (X.max() - X.min())  # min-max ile [0, 1] aralığı


def hata(X, Y):
    return np.linalg.norm(X - Y) / np.linalg.norm(X)  # göreli hata: ||X - Y||_F / ||X||_F


def nmf(X, k, iterasyon=1000, seed=0):
    rng = np.random.default_rng(seed)
    n, m = X.shape
    olcek = np.sqrt(X.mean() / k)
    W = rng.random((n,k)) * olcek + EPS
    H = rng.random((k,m)) * olcek + EPS
    hatalar = []
    for _ in range(iterasyon):
        W *= (X @ H.T) / (W @ (H @ H.T) + EPS)
        H *= (W.T @ X) / (W.T @ W @ H + EPS)
        hatalar.append(hata(X, W @ H))
    return W, H, hatalar


def pca(X, k):
    ortalama = X.mean(axis=0)  # ortalama yüz
    U, S, Vt = np.linalg.svd(X - ortalama, full_matrices=False)
    return Vt[:k], U[:, :k] * S[:k] @ Vt[:k] + ortalama  # bileşenler, yeniden oluşturulmuş veri


def ciz(goruntuler, baslik, dosya, cmap="gray"):
    satir = len(goruntuler) // 5
    fig, eksenler = plt.subplots(satir, 5, figsize=(10, 2 * satir + 1))
    for eksen, g in zip(eksenler.ravel(), goruntuler):
        sinir = abs(g).max()
        alt = -sinir if g.min() < 0 else 0  # negatif değer varsa 0 ortada kalır
        eksen.imshow(g.reshape(64, 64), cmap=cmap, vmin=alt, vmax=sinir)
        eksen.axis("off")
    fig.suptitle(baslik)
    fig.tight_layout()
    fig.savefig("outputs/" + dosya, dpi=150)
    plt.close(fig)


def main():
    os.makedirs("outputs", exist_ok=True)
    X = veri_yukle()
    ornek = [0, 50, 120, 200, 310]  # farklı kişilerden 5 yüz
    yuzler = [X[ornek]]
    fig, eksen = plt.subplots()
    satirlar = []
    for k in [5, 10, 20]:
        W, H, hatalar = nmf(X, k)
        V, Y = pca(X, k)
        seyrek = np.mean(H < 0.05 * H.max(axis=1, keepdims=True))  # bileşen maksimumunun %5'inden küçük
        satirlar.append(f"k = {k:2} | NMF hata {hatalar[-1]:.4f} | PCA hata {hata(X, Y):.4f} | "
                        f"H sıfıra yakın {seyrek:.1%} | negatif oran: NMF {np.mean(H < 0):.1%}, PCA {np.mean(V < 0):.1%}")
        ciz(H, f"NMF temel desenleri (k = {k})", f"nmf_bilesenler_k{k}.png")
        ciz(V, f"PCA bileşenleri (k = {k}) - kırmızı: pozitif, mavi: negatif", f"pca_bilesenler_k{k}.png", "RdBu_r")
        eksen.plot(hatalar, label=f"k = {k}")
        yuzler.append((W @ H)[ornek])
    eksen.set(xscale="log", xlabel="İterasyon", ylabel="Göreli hata", title="NMF yakınsaması")
    eksen.legend()
    fig.savefig("outputs/hata_egrisi.png", dpi=150)
    ciz(np.vstack(yuzler), "Yeniden oluşturma - satırlar: orijinal, k = 5, k = 10, k = 20", "yeniden_olusturma.png")
    metin = "\n".join(satirlar)
    print(metin)
    with open("outputs/sonuclar.txt", "w", encoding="utf-8") as f:
        f.write(metin + "\n")


if __name__ == "__main__":
    main()
