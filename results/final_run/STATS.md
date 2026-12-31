# UnBake final run: statistics

Full tables for both evaluation sets. Each object is one unit (its 4 bakes averaged first); differences are
method − `unbake`, per object, Wilcoxon signed-rank; the primary tests are Holm-corrected, the secondary ones are not.

## Objaverse: 100 objects, 400 inputs scored for every method (0 dropped)

### All objects (n = 100)

| Method | BC MAE | BC si3 | rough MAE | metal MAE | relit PSNR | relit SSIM | relit LPIPS | relit MAE |
|---|---|---|---|---|---|---|---|---|
| input as albedo | 0.1822 | 0.1417 | 0.2118 | 0.3824 | 16.53 | 0.7865 | 0.0472 | 0.1260 |
| TRELLIS.2 (unguided, 1024) | 0.1394 | 0.0926 | 0.4391 | 0.4073 | 15.11 | 0.6312 | 0.0707 | 0.1529 |
| SuperMat | 0.1262 | 0.0767 | 0.2255 | 0.3189 | 18.00 | 0.7736 | 0.0498 | 0.1084 |
| Material Anything † | 0.1726 | 0.1047 | 0.2614 | 0.5039 | 15.09 | 0.6704 | 0.0656 | 0.1484 |
| unbake | 0.1100 | 0.0626 | 0.1991 | 0.3076 | 19.04 | 0.8272 | 0.0390 | 0.0972 |
| unbake_no_blend | 0.1197 | 0.0725 | 0.1991 | 0.3076 | 18.56 | 0.8173 | 0.0417 | 0.1013 |
| supermat_fused_rm | 0.1262 | 0.0767 | 0.1991 | 0.3076 | 18.29 | 0.7885 | 0.0473 | 0.1060 |
| unbake_unguided | 0.1146 | 0.0662 | 0.1991 | 0.3076 | 18.86 | 0.8179 | 0.0409 | 0.0990 |
| unbake_unguided_no_blend | 0.1322 | 0.0781 | 0.1991 | 0.3076 | 17.99 | 0.7964 | 0.0454 | 0.1091 |
| abl_unguided_fused_rm | 0.1394 | 0.0926 | 0.1991 | 0.3076 | 17.41 | 0.7210 | 0.0560 | 0.1124 |
| abl_guided_fused_rm | 0.1257 | 0.0829 | 0.1991 | 0.3076 | 18.17 | 0.7655 | 0.0512 | 0.1039 |
| abl_ensemble_fused_rm | 0.1199 | 0.0736 | 0.1991 | 0.3076 | 18.46 | 0.7829 | 0.0531 | 0.1021 |
| abl_one_seed | 0.1248 | 0.0806 | 0.1991 | 0.3076 | 18.35 | 0.8097 | 0.0425 | 0.1026 |
| abl_constant_rm | 0.1197 | 0.0725 | 0.2122 | 0.3824 | 18.29 | 0.8127 | 0.0419 | 0.1053 |

† Material Anything: scored on the 98 of 100 objects it has (392 of 400 inputs; it failed on all inputs of 2 objects: 730e8ae49ecd, 93bf472ffcbe). The other rows use all objects; its paired differences below use the objects it shares with `unbake`.

Primary tests, difference = method minus `unbake` (positive MAE / negative PSNR: `unbake` is better)

| Method | Metric | Difference [95% CI] | p | Holm p | Method better |
|---|---|---|---|---|---|
| supermat_fused_rm | BC MAE | +0.0162 [+0.0113, +0.0214] | 9.5e-10 | 3.8e-09 | 19/100 |
| supermat_fused_rm | relit PSNR | -0.7446 [-0.9848, -0.5018] | 1.1e-08 | 3.3e-08 | 23/100 |
| unbake_unguided | BC MAE | +0.0046 [+0.0030, +0.0063] | 1.3e-06 | 2.6e-06 | 30/100 |
| unbake_unguided | relit PSNR | -0.1822 [-0.3089, -0.0637] | 0.01 | 0.01 | 42/100 |

Secondary, uncorrected, difference = method minus `unbake`

| Method | BC MAE | BC si3 | rough MAE | metal MAE | relit PSNR | relit SSIM | relit LPIPS | relit MAE |
|---|---|---|---|---|---|---|---|---|
| input as albedo | +0.0721 (p=5.2e-16) | +0.0791 (p=6.5e-18) | +0.0127 (p=0.11) | +0.0749 (p=0.00025) | -2.5065 (p=2e-15) | -0.0407 (p=1.6e-12) | +0.0082 (p=8.8e-12) | +0.0288 (p=1.4e-13) |
| TRELLIS.2 (unguided, 1024) | +0.0293 (p=9.4e-09) | +0.0300 (p=5.2e-16) | +0.2400 (p=2.3e-14) | +0.0997 (p=0.0003) | -3.9327 (p=6.6e-14) | -0.1960 (p=1.5e-17) | +0.0316 (p=9e-18) | +0.0557 (p=7.1e-12) |
| SuperMat | +0.0162 (p=9.5e-10) | +0.0141 (p=1.5e-14) | +0.0264 (p=0.002) | +0.0113 (p=0.42) | -1.0375 (p=7.5e-10) | -0.0536 (p=5.1e-15) | +0.0108 (p=1.5e-13) | +0.0112 (p=1.2e-08) |
| Material Anything † | +0.0652 (p=3.7e-15) | +0.0447 (p=8.6e-17) | +0.0627 (p=2.4e-07) | +0.1958 (p=3.1e-10) | -4.0949 (p=2e-17) | -0.1595 (p=8.6e-18) | +0.0275 (p=9.1e-18) | +0.0527 (p=7.2e-17) |
| unbake_no_blend | +0.0096 (p=0.0014) | +0.0099 (p=4.8e-06) | +0.0000 (p=1) | +0.0000 (p=1) | -0.4752 (p=0.00043) | -0.0099 (p=0.00029) | +0.0026 (p=0.00019) | +0.0041 (p=0.017) |
| supermat_fused_rm | +0.0162 (p=9.5e-10) | +0.0141 (p=1.5e-14) | +0.0000 (p=1) | +0.0000 (p=1) | -0.7446 (p=1.1e-08) | -0.0387 (p=8.1e-16) | +0.0082 (p=1.2e-13) | +0.0088 (p=8.5e-08) |
| unbake_unguided | +0.0046 (p=1.3e-06) | +0.0036 (p=1.2e-07) | +0.0000 (p=1) | +0.0000 (p=1) | -0.1822 (p=0.01) | -0.0093 (p=2.6e-12) | +0.0019 (p=1.7e-13) | +0.0018 (p=0.046) |
| unbake_unguided_no_blend | +0.0222 (p=3.5e-07) | +0.0155 (p=6.2e-10) | +0.0000 (p=1) | +0.0000 (p=1) | -1.0466 (p=1.6e-06) | -0.0308 (p=1.8e-11) | +0.0064 (p=1.3e-11) | +0.0119 (p=4.6e-05) |
| abl_unguided_fused_rm | +0.0293 (p=9.4e-09) | +0.0300 (p=5.2e-16) | +0.0000 (p=1) | +0.0000 (p=1) | -1.6304 (p=6.5e-09) | -0.1062 (p=1.1e-16) | +0.0170 (p=2e-16) | +0.0152 (p=1.5e-06) |
| abl_guided_fused_rm | +0.0156 (p=4.2e-06) | +0.0202 (p=7.8e-15) | +0.0000 (p=1) | +0.0000 (p=1) | -0.8642 (p=3.8e-06) | -0.0616 (p=1.1e-15) | +0.0122 (p=4.2e-15) | +0.0067 (p=0.00041) |
| abl_ensemble_fused_rm | +0.0098 (p=0.00023) | +0.0110 (p=8e-09) | +0.0000 (p=1) | +0.0000 (p=1) | -0.5790 (p=8.9e-05) | -0.0443 (p=3.6e-14) | +0.0141 (p=3.3e-15) | +0.0049 (p=0.0034) |
| abl_one_seed | +0.0148 (p=5e-05) | +0.0180 (p=3.9e-12) | +0.0000 (p=1) | +0.0000 (p=1) | -0.6914 (p=4e-05) | -0.0175 (p=1.2e-07) | +0.0035 (p=4.1e-06) | +0.0054 (p=0.0028) |
| abl_constant_rm | +0.0096 (p=0.0014) | +0.0099 (p=4.8e-06) | +0.0131 (p=0.11) | +0.0749 (p=0.00025) | -0.7451 (p=6.1e-07) | -0.0145 (p=8.6e-06) | +0.0029 (p=7.8e-05) | +0.0081 (p=2.3e-05) |

### New objects only (never used before) (n = 75)

| Method | BC MAE | BC si3 | rough MAE | metal MAE | relit PSNR | relit SSIM | relit LPIPS | relit MAE |
|---|---|---|---|---|---|---|---|---|
| input as albedo | 0.1794 | 0.1410 | 0.2021 | 0.4043 | 16.30 | 0.7829 | 0.0491 | 0.1286 |
| TRELLIS.2 (unguided, 1024) | 0.1385 | 0.0920 | 0.4616 | 0.4191 | 15.23 | 0.6330 | 0.0736 | 0.1512 |
| SuperMat | 0.1277 | 0.0773 | 0.2351 | 0.3323 | 17.76 | 0.7724 | 0.0511 | 0.1114 |
| Material Anything † | 0.1790 | 0.1070 | 0.2696 | 0.5093 | 14.85 | 0.6652 | 0.0695 | 0.1525 |
| unbake | 0.1104 | 0.0638 | 0.2023 | 0.3209 | 18.77 | 0.8251 | 0.0401 | 0.0996 |
| unbake_no_blend | 0.1189 | 0.0734 | 0.2023 | 0.3209 | 18.47 | 0.8160 | 0.0430 | 0.1014 |
| supermat_fused_rm | 0.1277 | 0.0773 | 0.2023 | 0.3209 | 18.01 | 0.7874 | 0.0484 | 0.1095 |
| unbake_unguided | 0.1145 | 0.0666 | 0.2023 | 0.3209 | 18.62 | 0.8170 | 0.0417 | 0.1009 |
| unbake_unguided_no_blend | 0.1298 | 0.0773 | 0.2023 | 0.3209 | 17.98 | 0.7970 | 0.0463 | 0.1081 |
| abl_unguided_fused_rm | 0.1385 | 0.0920 | 0.2023 | 0.3209 | 17.36 | 0.7217 | 0.0579 | 0.1122 |
| abl_guided_fused_rm | 0.1258 | 0.0835 | 0.2023 | 0.3209 | 18.07 | 0.7662 | 0.0532 | 0.1046 |
| abl_ensemble_fused_rm | 0.1194 | 0.0744 | 0.2023 | 0.3209 | 18.32 | 0.7834 | 0.0545 | 0.1027 |
| abl_one_seed | 0.1249 | 0.0816 | 0.2023 | 0.3209 | 18.27 | 0.8079 | 0.0441 | 0.1030 |
| abl_constant_rm | 0.1189 | 0.0734 | 0.2026 | 0.4043 | 18.14 | 0.8111 | 0.0431 | 0.1064 |

† Material Anything: scored on the 74 of 75 objects it has (296 of 300 inputs; it failed on all inputs of 1 object: 730e8ae49ecd). The other rows use all objects; its paired differences below use the objects it shares with `unbake`.

Primary tests, difference = method minus `unbake` (positive MAE / negative PSNR: `unbake` is better)

| Method | Metric | Difference [95% CI] | p | Holm p | Method better |
|---|---|---|---|---|---|
| supermat_fused_rm | BC MAE | +0.0173 [+0.0121, +0.0226] | 7.4e-09 | 2.9e-08 | 12/75 |
| supermat_fused_rm | relit PSNR | -0.7686 [-1.0362, -0.4863] | 3.5e-07 | 1e-06 | 17/75 |
| unbake_unguided | BC MAE | +0.0041 [+0.0023, +0.0059] | 0.0001 | 0.0002 | 24/75 |
| unbake_unguided | relit PSNR | -0.1498 [-0.3040, -0.0000] | 0.14 | 0.14 | 35/75 |

Secondary, uncorrected, difference = method minus `unbake`

| Method | BC MAE | BC si3 | rough MAE | metal MAE | relit PSNR | relit SSIM | relit LPIPS | relit MAE |
|---|---|---|---|---|---|---|---|---|
| input as albedo | +0.0690 (p=4.6e-12) | +0.0772 (p=8.2e-14) | -0.0002 (p=0.81) | +0.0834 (p=4.9e-05) | -2.4739 (p=1.1e-11) | -0.0422 (p=9.3e-10) | +0.0090 (p=5.5e-10) | +0.0291 (p=2.6e-10) |
| TRELLIS.2 (unguided, 1024) | +0.0281 (p=2.3e-06) | +0.0282 (p=2.9e-12) | +0.2593 (p=3e-12) | +0.0981 (p=0.002) | -3.5400 (p=7.2e-10) | -0.1921 (p=2.2e-13) | +0.0334 (p=1.1e-13) | +0.0517 (p=3.1e-08) |
| SuperMat | +0.0173 (p=7.4e-09) | +0.0136 (p=1.5e-11) | +0.0328 (p=0.00098) | +0.0114 (p=0.3) | -1.0103 (p=3.1e-07) | -0.0527 (p=7.2e-11) | +0.0110 (p=2.2e-10) | +0.0118 (p=1.2e-06) |
| Material Anything † | +0.0709 (p=1.9e-12) | +0.0461 (p=7.9e-13) | +0.0660 (p=3e-06) | +0.1889 (p=3e-07) | -4.0413 (p=1.8e-13) | -0.1631 (p=8.1e-14) | +0.0300 (p=8.7e-14) | +0.0541 (p=5.6e-13) |
| unbake_no_blend | +0.0085 (p=0.023) | +0.0096 (p=7.2e-05) | +0.0000 (p=1) | +0.0000 (p=1) | -0.3097 (p=0.035) | -0.0091 (p=0.0042) | +0.0029 (p=0.00095) | +0.0019 (p=0.29) |
| supermat_fused_rm | +0.0173 (p=7.4e-09) | +0.0136 (p=1.5e-11) | +0.0000 (p=1) | +0.0000 (p=1) | -0.7686 (p=3.5e-07) | -0.0376 (p=2.8e-12) | +0.0083 (p=9.2e-11) | +0.0099 (p=7.3e-07) |
| unbake_unguided | +0.0041 (p=0.0001) | +0.0028 (p=4.6e-06) | +0.0000 (p=1) | +0.0000 (p=1) | -0.1498 (p=0.14) | -0.0081 (p=5.2e-08) | +0.0015 (p=2.4e-09) | +0.0014 (p=0.3) |
| unbake_unguided_no_blend | +0.0194 (p=6.1e-05) | +0.0136 (p=1.2e-07) | +0.0000 (p=1) | +0.0000 (p=1) | -0.7977 (p=0.00081) | -0.0281 (p=1.2e-08) | +0.0061 (p=1.4e-08) | +0.0085 (p=0.0069) |
| abl_unguided_fused_rm | +0.0281 (p=2.3e-06) | +0.0282 (p=2.9e-12) | +0.0000 (p=1) | +0.0000 (p=1) | -1.4134 (p=1.1e-05) | -0.1034 (p=2e-12) | +0.0178 (p=2.8e-12) | +0.0127 (p=0.0006) |
| abl_guided_fused_rm | +0.0154 (p=0.00013) | +0.0198 (p=8.9e-12) | +0.0000 (p=1) | +0.0000 (p=1) | -0.7018 (p=0.0016) | -0.0589 (p=2e-11) | +0.0131 (p=3.4e-11) | +0.0050 (p=0.031) |
| abl_ensemble_fused_rm | +0.0090 (p=0.0029) | +0.0106 (p=1.7e-07) | +0.0000 (p=1) | +0.0000 (p=1) | -0.4530 (p=0.0094) | -0.0417 (p=2.7e-10) | +0.0143 (p=3.4e-11) | +0.0031 (p=0.093) |
| abl_one_seed | +0.0145 (p=0.001) | +0.0178 (p=2.3e-09) | +0.0000 (p=1) | +0.0000 (p=1) | -0.5023 (p=0.01) | -0.0172 (p=2.8e-05) | +0.0040 (p=2.2e-05) | +0.0035 (p=0.12) |
| abl_constant_rm | +0.0085 (p=0.023) | +0.0096 (p=7.2e-05) | +0.0003 (p=0.79) | +0.0834 (p=4.9e-05) | -0.6394 (p=0.00016) | -0.0140 (p=0.00017) | +0.0029 (p=0.0003) | +0.0069 (p=0.00071) |

## DTC

Running (100 objects, 400 inputs, of which 70 objects never used in earlier experiments). The tables follow when all
batches are done.
