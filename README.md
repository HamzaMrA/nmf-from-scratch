# NMF from Scratch

Non-negative Matrix Factorization (NMF) written with NumPy only, applied to face images and compared with PCA.

The data matrix `X` (400 faces × 4096 pixels) is approximated by two non-negative matrices, `X ≈ W H`:

- each row of `H` is a **basis image** shared by all faces,
- each row of `W` tells how much of every basis image a face contains.

Both are learned with the multiplicative update rules of Lee and Seung, where `*` and `/` are element-wise:

```
W ← W * (X Hᵀ) / (W H Hᵀ)
H ← H * (Wᵀ X) / (Wᵀ W H)
```

## Results

Relative reconstruction error `‖X − WH‖ / ‖X‖` (Frobenius norm) after 1000 iterations with seed 0:

| k | NMF error | PCA error | Near-zero entries in H* |
|---:|---:|---:|---:|
| 5 | 0.1651 | 0.1634 | 8.4% |
| 10 | 0.1450 | 0.1419 | 15.6% |
| 20 | 0.1225 | 0.1177 | 26.1% |

\* Entries smaller than 5% of the largest value in their own basis image.

PCA has a slightly lower error; it also uses the mean face in addition to its k components. In return, NMF components contain no negative values, so a face is built only by adding basis images together.

**NMF basis images (k = 10)**

![NMF basis images](outputs/nmf_bilesenler_k10.png)

**PCA components (k = 10)**, red is positive and blue is negative

![PCA components](outputs/pca_bilesenler_k10.png)

**Reconstruction**, rows from top to bottom: original, k = 5, k = 10, k = 20

![Reconstruction](outputs/yeniden_olusturma.png)

**Convergence**

![Error curve](outputs/hata_egrisi.png)

## Usage

```
pip install -r requirements.txt
python nmf.py
```

Run it from the repository folder; images and the result table are written to `outputs/`. The dataset is downloaded by scikit-learn on the first run.

## Files

| File | Content |
|---|---|
| `nmf.py` | NMF, PCA comparison and plots |
| `outputs/` | Generated images and `sonuclar.txt` (result table) |
| `DOKUMANTASYON.md` | Derivation of the update rules and code walkthrough (in Turkish) |

## References

- D. D. Lee, H. S. Seung, "Learning the parts of objects by non-negative matrix factorization", *Nature*, 401, 1999.
- D. D. Lee, H. S. Seung, "Algorithms for Non-negative Matrix Factorization", *NIPS 13*, 2001.
- Olivetti Faces dataset, AT&T Laboratories Cambridge, loaded with scikit-learn.
