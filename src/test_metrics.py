import numpy as np
from metrics import linear_cka, mean_cosine

rng = np.random.default_rng(0)
X = rng.normal(size=(50, 16))

# identity
assert abs(linear_cka(X, X) - 1.0) < 1e-10
assert abs(mean_cosine(X, X) - 1.0) < 1e-10

# invariance to isotropic scale and orthogonal rotation
Q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
assert abs(linear_cka(X, 3.7 * X @ Q) - 1.0) < 1e-8

# cosine is sign sensitive, CKA is not
assert abs(mean_cosine(X, -X) + 1.0) < 1e-10
assert abs(linear_cka(X, -X) - 1.0) < 1e-10

# CKA carries a positive small-sample bias ~ n_features/n_samples. Unrelated
# data does NOT score 0, so every reported CKA needs a random baseline next to
# it. Pin that behaviour here so it cannot silently change.
few = linear_cka(X, rng.normal(size=(50, 16)))
many = linear_cka(rng.normal(size=(2000, 16)), rng.normal(size=(2000, 16)))
assert 0.15 < few < 0.40, few
assert many < 0.03, many
assert many < few
print(f"metrics tests PASS (cka bias: n=50 -> {few:.3f}, n=2000 -> {many:.4f})")
