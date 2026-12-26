# The minimum and maximum bisections of a random regular graph sum to at most dn/2 + O(√n) in expectation

Zenodo: [doi:10.5281/zenodo.24985222](https://doi.org/10.5281/zenodo.24985222) (all versions).

Yitzchak Shmalo

Let MinBis and MaxBis be the smallest and largest numbers of edges crossing a partition of the vertex set into two halves. Zdeborová and Boettcher conjectured, and Bandeira posed as an open problem, that for a random d-regular graph on n vertices MinBis + MaxBis = dn/2 + o(n). We prove the upper half. In the configuration model, for all even n and all d >= 1, E[(MinBis + MaxBis - dn/2)_+] <= (1 + 2^(-1/2)) √(dn); for the uniform simple d-regular graph the same holds with a constant depending on the probability that the configuration model is simple, hence O_d(√n) at fixed d and O(d^(3/2) √n) for d = o(√n). The proof labels the edges of a partially paired configuration as ferromagnetic or antiferromagnetic and differentiates the expected ground-state cost in the fraction of ferromagnetic labels. The missing lower half would follow from a bound on the classes of vertices whose relative sides agree in every optimal bisection, when a small fixed fraction of the half-edges is unpaired. We also compare the laws of the cut sizes of two prescribed bisections and their reflections, and show that no such comparison holds for three bisections.

`main.tex` and [`main.pdf`](main.pdf) are the paper. The scripts in `code/` (`author`, `degree_two_and_parity.py`, `odd_half_sharpness.py`, `onesided_identity.py`, `reflection_check.py`, `weight_ratio.py`) produce the files in `data/`; each remark in the paper that quotes a number names the script behind it.
