# v9 summary (v9_20261216_033952), t@1e-06 in s (setup included), medians over seeds

| dataset | TNT default | TNT lean | TNT lean + chol64 | TNT lean + chol32 | Accel old setup | Accel new setup | Accel new setup + float |
|---|---|---|---|---|---|---|---|
| cubicle | 1.88 (32/112) | 1.4 (32/112) | 1.44 (32/112) | -- | 0.967 (33/93) | 0.879 (33/93) | -- |
| grid3D | 2.25 (18/29) | 1.75 (18/29) | 1.7 (18/29) | -- | 1.72 (18/32) | 1.71 (18/32) | -- |
| parking-garage | n.r. (323/12545) | n.r. (334/12395) | n.r. (334/12395) | -- | 10.6 (200/6653) | 7.78 (201/6891) | -- |
| rim | 8.53 (42/402) | 7.37 (41/362) | 7.42 (41/341) | -- | 7.05 (52/424) | 7.11 (52/442) | -- |
| sphere2500 | 0.528 (21/85) | 0.427 (21/85) | 0.424 (21/85) | -- | 0.261 (21/60) | 0.234 (21/60) | -- |
| torus3D | 0.588 (17/15) | 0.423 (17/15) | 0.415 (17/15) | -- | 0.347 (18/24) | 0.294 (18/24) | -- |

(outer/inner iterations in brackets)

## Speedups on t@eps

| dataset | lean vs TNT | float vs double precond (TNT lean) | TNT lean+float vs TNT | Accel new vs old setup | Accel new setup+float vs old | Accel new setup+float vs TNT | Accel+float vs TNT lean+float |
|---|---|---|---|---|---|---|---|
| cubicle | 1.34x | -- | -- | 1.10x | -- | -- | -- |
| grid3D | 1.28x | -- | -- | 1.00x | -- | -- | -- |
| parking-garage | -- | -- | -- | 1.36x | -- | -- | -- |
| rim | 1.16x | -- | -- | 0.99x | -- | -- | -- |
| sphere2500 | 1.23x | -- | -- | 1.12x | -- | -- | -- |
| torus3D | 1.39x | -- | -- | 1.18x | -- | -- | -- |

## Setup (s): Accel old / new / new+float, TNT default / lean+chol32

| dataset | A0 | A1 | A2 | T0 | T3 |
|---|---|---|---|---|---|
| cubicle | 0.183 | 0.097 | -- | 0.106 | -- |
| grid3D | 0.847 | 0.798 | -- | 0.508 | -- |
| parking-garage | 0.041 | 0.028 | -- | 0.040 | -- |
| rim | 0.330 | 0.220 | -- | 0.208 | -- |
| sphere2500 | 0.057 | 0.035 | -- | 0.058 | -- |
| torus3D | 0.129 | 0.087 | -- | 0.131 | -- |

## Lean pieces one at a time (1 seed): total time (s), vs TNT default

| dataset | T0 | pg | hs | obj | hvp | retract | metric | all |
|---|---|---|---|---|---|---|---|---|
| cubicle | 2.06 | 1.89 (1.09x) | 2.82 (0.73x) | 2.15 (0.96x) | 2.15 (0.96x) | 2.01 (1.02x) | 2.07 (0.99x) | 1.58 (1.31x) |
| grid3D | 2.5 | 2.27 (1.10x) | 3.09 (0.81x) | 2.42 (1.03x) | 3.36 (0.74x) | 2.35 (1.06x) | 2.37 (1.06x) | 1.98 (1.26x) |
| parking-garage | 21.4 | 16.7 (1.29x) | 16.7 (1.29x) | 16.8 (1.28x) | 18.6 (1.15x) | 17.6 (1.22x) | 16.9 (1.27x) | 24.6 (0.87x) |
| rim | 10.1 | 10.2 (0.99x) | 10.5 (0.95x) | 10.2 (0.98x) | 11 (0.91x) | 10.7 (0.94x) | 11.2 (0.90x) | 8.7 (1.16x) |
| sphere2500 | 0.588 | 0.554 (1.06x) | 0.574 (1.02x) | 0.589 (1.00x) | 0.62 (0.95x) | 0.559 (1.05x) | 0.597 (0.98x) | 0.485 (1.21x) |
| torus3D | 0.647 | 0.675 (0.96x) | 0.619 (1.04x) | 0.635 (1.02x) | 0.672 (0.96x) | 0.615 (1.05x) | 0.661 (0.98x) | 0.479 (1.35x) |

## Accel setup timers (profile run, 1 seed)

### R_A0
```
[setup:reduced] copy Ac + translation factor 0.347264 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 6.456689 ms
[setup:reduced] B = Ac^T C 0.866781 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 2.406027 ms
[setup:reduced] validate 0.006777 ms
[setup:precond] Af = C*R 0.518646 ms
[setup:precond] A_bar extraction 0.924236 ms
[setup:precond] M_bar = A_bar^T A_bar 2.277548 ms
[setup:precond] symmetrize 1.068131 ms
[setup:precond] Gershgorin bound + mu 0.19064 ms
[setup:precond] CHOLMOD analyze (AMD) 2.924407 ms
[setup:precond] CHOLMOD analyze (METIS) 11.68249 ms
[setup:precond] CHOLMOD factorize 6.844502 ms
[setup:precond] ordering=METIS nnz(L)=219050 float=0
[precond] CHOLMOD: amd_lnz=198020 final_lnz=219050 ordering=METIS supernodal=1
[setup:bridge] reduced problem 22.45795 ms, preconditioner 26.457734 ms, total 48.915684 ms
[setup:reduced] copy Ac + translation factor 0.329021 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 4.407387 ms
[setup:reduced] B = Ac^T C 0.679543 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 1.875876 ms
[setup:reduced] validate 0.004097 ms
[setup:precond] Af = C*R 0.366777 ms
[setup:precond] A_bar extraction 0.742015 ms
[setup:precond] M_bar = A_bar^T A_bar 2.153955 ms
[setup:precond] symmetrize 1.613437 ms
[setup:precond] Gershgorin bound + mu 0.180365 ms
[setup:precond] CHOLMOD analyze (AMD) 2.964673 ms
[setup:precond] CHOLMOD analyze (METIS) 20.588671 ms
[setup:precond] CHOLMOD factorize 12.117037 ms
[setup:precond] ordering=METIS nnz(L)=668536 float=0
[precond] CHOLMOD: amd_lnz=672903 final_lnz=668536 ordering=METIS supernodal=1
[setup:bridge] reduced problem 22.099275 ms, preconditioner 40.758918 ms, total 62.858193 ms
[setup:reduced] copy Ac + translation factor 0.64169 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 8.027623 ms
[setup:reduced] B = Ac^T C 1.304823 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 3.534008 ms
[setup:reduced] validate 0.004667 ms
[setup:precond] Af = C*R 0.708471 ms
[setup:precond] A_bar extraction 1.454361 ms
[setup:precond] M_bar = A_bar^T A_bar 4.412393 ms
[setup:precond] symmetrize 3.102831 ms
[setup:precond] Gershgorin bound + mu 0.382588 ms
[setup:precond] CHOLMOD analyze (AMD) 8.599342 ms
[setup:precond] CHOLMOD analyze (METIS) 47.87059 ms
[setup:precond] CHOLMOD factorize 25.750817 ms
[setup:precond] ordering=METIS nnz(L)=1375685 float=0
[precond] CHOLMOD: amd_lnz=1422757 final_lnz=1375685 ordering=METIS supernodal=1
[setup:bridge] reduced problem 43.310344 ms, preconditioner 92.315797 ms, total 135.626141 ms
[setup:reduced] copy Ac + translation factor 0.857811 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 8.822103 ms
[setup:reduced] B = Ac^T C 1.882398 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 2.918417 ms
[setup:reduced] validate 0.006411 ms
[setup:precond] Af = C*R 1.455978 ms
[setup:precond] A_bar extraction 1.958117 ms
[setup:precond] M_bar = A_bar^T A_bar 4.012446 ms
[setup:precond] symmetrize 2.448086 ms
[setup:precond] Gershgorin bound + mu 0.429162 ms
[setup:precond] CHOLMOD analyze (AMD) 14.16001 ms
[setup:precond] CHOLMOD analyze (METIS) 81.758899 ms
[setup:precond] CHOLMOD factorize 32.944281 ms
[setup:precond] ordering=METIS nnz(L)=1369778 float=0
[precond] CHOLMOD: amd_lnz=1363623 final_lnz=1369778 ordering=METIS supernodal=1
[setup:bridge] reduced problem 48.799657 ms, preconditioner 139.210959 ms, total 188.010616 ms
[setup:reduced] copy Ac + translation factor 1.758969 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 22.603363 ms
[setup:reduced] B = Ac^T C 3.118196 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 8.424178 ms
[setup:reduced] validate 0.00805 ms
[setup:precond] Af = C*R 1.857496 ms
[setup:precond] A_bar extraction 3.767411 ms
[setup:precond] M_bar = A_bar^T A_bar 9.478566 ms
[setup:precond] symmetrize 4.948781 ms
[setup:precond] Gershgorin bound + mu 0.861606 ms
[setup:precond] CHOLMOD analyze (AMD) 22.464693 ms
[setup:precond] CHOLMOD analyze (METIS) 139.686062 ms
[setup:precond] CHOLMOD factorize 344.478768 ms
[setup:precond] ordering=METIS nnz(L)=10841406 float=0
[precond] CHOLMOD: amd_lnz=15710451 final_lnz=10841406 ordering=METIS supernodal=1
[setup:bridge] reduced problem 377.100514 ms, preconditioner 527.600146 ms, total 904.70066 ms
[setup:reduced] copy Ac + translation factor 1.919386 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 15.734133 ms
[setup:reduced] B = Ac^T C 3.69478 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 5.983156 ms
[setup:reduced] validate 0.010861 ms
[setup:precond] Af = C*R 2.783708 ms
[setup:precond] A_bar extraction 3.729741 ms
[setup:precond] M_bar = A_bar^T A_bar 8.807087 ms
[setup:precond] symmetrize 3.921963 ms
[setup:precond] Gershgorin bound + mu 0.876254 ms
[setup:precond] CHOLMOD analyze (AMD) 26.623895 ms
[setup:precond] CHOLMOD analyze (METIS) 157.803615 ms
[setup:precond] CHOLMOD factorize 58.155937 ms
[setup:precond] ordering=METIS nnz(L)=2502672 float=0
[precond] CHOLMOD: amd_lnz=2936553 final_lnz=2502672 ordering=METIS supernodal=1
[setup:bridge] reduced problem 104.083605 ms, preconditioner 262.756951 ms, total 366.840556 ms
```
### R_A1
```
[setup:reduced] copy Ac + translation factor 0.369247 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 6.616372 ms
[setup:reduced] B = Ac^T C 0.931767 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 2.449142 ms
[setup:reduced] validate 0.00513 ms
[setup:precond] Af = C*R 0.530235 ms
[setup:precond] A_bar extraction 0.977319 ms
[setup:precond] M_bar = A_bar^T A_bar 2.408453 ms
[setup:precond] symmetrize (skipped) 0.005986 ms
[setup:precond] Gershgorin bound + mu 0.200772 ms
[setup:precond] CHOLMOD analyze (CHOLMOD picks ordering) 2.871738 ms
[setup:precond] CHOLMOD factorize 3.957245 ms
[setup:precond] ordering=AMD nnz(L)=198020 float=0
[precond] CHOLMOD: amd_lnz=198020 final_lnz=198020 ordering=AMD (METIS not available in CHOLMOD) supernodal=0
[setup:bridge] reduced problem 23.253255 ms, preconditioner 10.973109 ms, total 34.226364 ms
[setup:reduced] copy Ac + translation factor 0.262951 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 4.431672 ms
[setup:reduced] B = Ac^T C 0.679637 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 1.883569 ms
[setup:reduced] validate 0.004094 ms
[setup:precond] Af = C*R 0.358218 ms
[setup:precond] A_bar extraction 0.767368 ms
[setup:precond] M_bar = A_bar^T A_bar 2.103124 ms
[setup:precond] symmetrize (skipped) 0.004484 ms
[setup:precond] Gershgorin bound + mu 0.203378 ms
[setup:precond] CHOLMOD analyze (CHOLMOD picks ordering) 2.975065 ms
[setup:precond] CHOLMOD factorize 11.232973 ms
[setup:precond] ordering=AMD nnz(L)=672903 float=0
[precond] CHOLMOD: amd_lnz=672903 final_lnz=672903 ordering=AMD (METIS not available in CHOLMOD) supernodal=1
[setup:bridge] reduced problem 22.154974 ms, preconditioner 17.672947 ms, total 39.827921 ms
[setup:reduced] copy Ac + translation factor 0.637117 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 8.018676 ms
[setup:reduced] B = Ac^T C 1.346098 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 3.578992 ms
[setup:reduced] validate 0.006799 ms
[setup:precond] Af = C*R 0.703246 ms
[setup:precond] A_bar extraction 1.455081 ms
[setup:precond] M_bar = A_bar^T A_bar 4.441746 ms
[setup:precond] symmetrize (skipped) 0.007295 ms
[setup:precond] Gershgorin bound + mu 0.441604 ms
[setup:precond] CHOLMOD analyze (CHOLMOD picks ordering) 8.559347 ms
[setup:precond] CHOLMOD factorize 25.799039 ms
[setup:precond] ordering=AMD nnz(L)=1422757 float=0
[precond] CHOLMOD: amd_lnz=1422757 final_lnz=1422757 ordering=AMD (METIS not available in CHOLMOD) supernodal=1
[setup:bridge] reduced problem 43.117261 ms, preconditioner 41.437017 ms, total 84.554278 ms
[setup:reduced] copy Ac + translation factor 0.827852 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 8.764633 ms
[setup:reduced] B = Ac^T C 1.875047 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 2.936365 ms
[setup:reduced] validate 0.005605 ms
[setup:precond] Af = C*R 1.48676 ms
[setup:precond] A_bar extraction 2.001861 ms
[setup:precond] M_bar = A_bar^T A_bar 4.047494 ms
[setup:precond] symmetrize (skipped) 0.009692 ms
[setup:precond] Gershgorin bound + mu 0.447892 ms
[setup:precond] CHOLMOD analyze (CHOLMOD picks ordering) 14.161835 ms
[setup:precond] CHOLMOD factorize 29.482208 ms
[setup:precond] ordering=AMD nnz(L)=1363623 float=0
[precond] CHOLMOD: amd_lnz=1363623 final_lnz=1363623 ordering=AMD (METIS not available in CHOLMOD) supernodal=1
[setup:bridge] reduced problem 48.725364 ms, preconditioner 51.669793 ms, total 100.395157 ms
[setup:reduced] copy Ac + translation factor 1.753573 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 22.584807 ms
[setup:reduced] B = Ac^T C 3.081448 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 8.422779 ms
[setup:reduced] validate 0.007119 ms
[setup:precond] Af = C*R 1.924332 ms
[setup:precond] A_bar extraction 3.701642 ms
[setup:precond] M_bar = A_bar^T A_bar 9.633119 ms
[setup:precond] symmetrize (skipped) 0.008172 ms
[setup:precond] Gershgorin bound + mu 0.957399 ms
[setup:precond] CHOLMOD analyze (CHOLMOD picks ordering) 153.505617 ms
[setup:precond] CHOLMOD factorize 217.663606 ms
[setup:precond] ordering=METIS nnz(L)=10841406 float=0
[precond] CHOLMOD: amd_lnz=10841406 final_lnz=10841406 ordering=METIS supernodal=1
[setup:bridge] reduced problem 382.641286 ms, preconditioner 387.428126 ms, total 770.069412 ms
[setup:reduced] copy Ac + translation factor 1.437002 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 15.773045 ms
[setup:reduced] B = Ac^T C 3.447795 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 5.778209 ms
[setup:reduced] validate 0.008662 ms
[setup:precond] Af = C*R 2.947764 ms
[setup:precond] A_bar extraction 4.566069 ms
[setup:precond] M_bar = A_bar^T A_bar 9.234733 ms
[setup:precond] symmetrize (skipped) 0.012668 ms
[setup:precond] Gershgorin bound + mu 0.863273 ms
[setup:precond] CHOLMOD analyze (CHOLMOD picks ordering) 26.760529 ms
[setup:precond] CHOLMOD factorize 64.193945 ms
[setup:precond] ordering=AMD nnz(L)=2936553 float=0
[precond] CHOLMOD: amd_lnz=2936553 final_lnz=2936553 ordering=AMD (METIS not available in CHOLMOD) supernodal=1
[setup:bridge] reduced problem 104.88293 ms, preconditioner 108.670821 ms, total 213.553751 ms
```
### R_A2
```
[setup:reduced] copy Ac + translation factor 0.334736 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 6.389479 ms
[setup:reduced] B = Ac^T C 0.859634 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 2.386211 ms
[setup:reduced] validate 0.004652 ms
[setup:precond] Af = C*R 0.521848 ms
[setup:precond] A_bar extraction 0.927982 ms
[setup:precond] M_bar = A_bar^T A_bar 2.291587 ms
[setup:precond] symmetrize (skipped) 0.004308 ms
[setup:precond] Gershgorin bound + mu 0.183105 ms
[setup:reduced] copy Ac + translation factor 0.283406 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 4.39358 ms
[setup:reduced] B = Ac^T C 0.678737 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 1.868348 ms
[setup:reduced] validate 0.005442 ms
[setup:precond] Af = C*R 0.365449 ms
[setup:precond] A_bar extraction 0.749962 ms
[setup:precond] M_bar = A_bar^T A_bar 2.165376 ms
[setup:precond] symmetrize (skipped) 0.005318 ms
[setup:precond] Gershgorin bound + mu 0.175647 ms
[setup:reduced] copy Ac + translation factor 0.970921 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 8.623458 ms
[setup:reduced] B = Ac^T C 1.338966 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 3.495766 ms
[setup:reduced] validate 0.005459 ms
[setup:precond] Af = C*R 0.720444 ms
[setup:precond] A_bar extraction 1.436203 ms
[setup:precond] M_bar = A_bar^T A_bar 4.722059 ms
[setup:precond] symmetrize (skipped) 0.009111 ms
[setup:precond] Gershgorin bound + mu 0.488036 ms
[setup:reduced] copy Ac + translation factor 1.45458 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 10.823143 ms
[setup:reduced] B = Ac^T C 2.207806 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 3.560833 ms
[setup:reduced] validate 0.015044 ms
[setup:precond] Af = C*R 1.841593 ms
[setup:precond] A_bar extraction 2.678345 ms
[setup:precond] M_bar = A_bar^T A_bar 4.780341 ms
[setup:precond] symmetrize (skipped) 0.015738 ms
[setup:precond] Gershgorin bound + mu 0.546024 ms
[setup:reduced] copy Ac + translation factor 1.747542 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 22.502035 ms
[setup:reduced] B = Ac^T C 3.115314 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 8.806059 ms
[setup:reduced] validate 0.00677 ms
[setup:precond] Af = C*R 2.04033 ms
[setup:precond] A_bar extraction 3.908013 ms
[setup:precond] M_bar = A_bar^T A_bar 9.427269 ms
[setup:precond] symmetrize (skipped) 0.007852 ms
[setup:precond] Gershgorin bound + mu 1.030369 ms
[setup:reduced] copy Ac + translation factor 2.201629 ms
[setup:reduced] Qc = Ac^T Ac (9N x 9N) 16.109911 ms
[setup:reduced] B = Ac^T C 3.45569 ms
[setup:reduced] Qc_bar, B_bar + Kronecker check 6.09081 ms
[setup:reduced] validate 0.013342 ms
[setup:precond] Af = C*R 3.127445 ms
[setup:precond] A_bar extraction 4.255329 ms
[setup:precond] M_bar = A_bar^T A_bar 7.514278 ms
[setup:precond] symmetrize (skipped) 0.010682 ms
[setup:precond] Gershgorin bound + mu 0.910977 ms
```
