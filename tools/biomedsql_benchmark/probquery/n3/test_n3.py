"""The coverage of build_n3.py against its definition, voxel by voxel, on a small grid."""
import numpy as np
from build_n3 import CUT, SIGMA, coverage


def test_coverage_against_definition():
    rng = np.random.default_rng(0)
    lab = rng.integers(0, 5, (14, 13, 12))
    aff = np.diag([-2.0, 2.0, 2.05, 1.0]); aff[:3, 3] = [14, -12, -10]
    study = rng.integers(0, 6, 30)
    xyz = rng.integers(-16, 17, (30, 3)).astype(float)
    t = coverage(study, xyz, lab, aff, chunk=7).set_index(["study", "region"])
    vox = np.stack(np.meshgrid(*[np.arange(n) for n in lab.shape], indexing="ij"), -1).reshape(-1, 3)
    mm = vox @ aff[:3, :3] + aff[:3, 3]
    for s in range(6):
        d2 = ((mm[:, None] - xyz[study == s][None]) ** 2).sum(2)
        g = np.where(d2 <= CUT ** 2, np.exp(-d2 / (2 * SIGMA ** 2)), 0).max(1)
        for r in range(1, 5):
            k = lab.ravel() == r
            row = t.loc[(s, r)] if (s, r) in t.index else dict(half=0, integrated=0)
            assert abs(row["half"] - (d2.min(1)[k] <= 25.0 + 1e-9).mean()) < 1e-12
            assert abs(row["integrated"] - g[k].mean()) < 1e-12


if __name__ == "__main__":
    test_coverage_against_definition()
    print("ok")
