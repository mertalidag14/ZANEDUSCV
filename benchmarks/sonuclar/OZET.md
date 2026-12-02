# Genis karsilastirma

Siniflandirmada dogruluk, regresyonda R2. Ortalama ± standart sapma, 2x5 katli CV.

| Veri | Satır | ZANEDUSCV | XGBoost | LightGBM | CatBoost | ZANEDUSCV - XGBoost | ZANEDUSCV - LightGBM | ZANEDUSCV - CatBoost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| teknotahmin | 970 | 0.749 ± 0.023 | 0.751 ± 0.027 | 0.745 ± 0.027 | 0.752 ± 0.030 | berabere | berabere | berabere |
| credit-g | 1000 | 0.758 ± 0.023 | 0.746 ± 0.026 | 0.738 ± 0.033 | 0.752 ± 0.030 | berabere | berabere | berabere |
| diabetes | 768 | 0.760 ± 0.032 | 0.749 ± 0.026 | 0.750 ± 0.030 | 0.759 ± 0.022 | berabere | berabere | berabere |
| blood-transfusion | 748 | 0.777 ± 0.017 | 0.767 ± 0.021 | 0.758 ± 0.028 | 0.789 ± 0.016 | berabere | berabere | berabere |
| ilpd | 583 | 0.707 ± 0.031 | 0.709 ± 0.022 | 0.703 ± 0.019 | 0.707 ± 0.025 | berabere | berabere | berabere |
| banknote | 1372 | 0.999 ± 0.002 | 0.995 ± 0.003 | 0.997 ± 0.003 | 0.998 ± 0.002 | berabere | berabere | berabere |
| vehicle | 846 | 0.800 ± 0.020 | 0.748 ± 0.021 | 0.751 ± 0.019 | 0.767 ± 0.024 | kazandı | kazandı | kazandı |
| segment | 2310 | 0.984 ± 0.004 | 0.982 ± 0.003 | 0.983 ± 0.004 | 0.983 ± 0.004 | berabere | berabere | berabere |
| qsar-biodeg | 1055 | 0.868 ± 0.013 | 0.851 ± 0.018 | 0.861 ± 0.019 | 0.864 ± 0.023 | berabere | berabere | berabere |
| climate-crashes | 540 | 0.913 ± 0.012 | 0.904 ± 0.019 | 0.908 ± 0.010 | 0.914 ± 0.010 | berabere | berabere | berabere |
| kc1 | 2109 | 0.860 ± 0.009 | 0.854 ± 0.012 | 0.855 ± 0.008 | 0.860 ± 0.007 | berabere | berabere | berabere |
| pc1 | 1109 | 0.930 ± 0.004 | 0.932 ± 0.007 | 0.936 ± 0.009 | 0.938 ± 0.009 | berabere | berabere | berabere |
| tic-tac-toe | 958 | 0.994 ± 0.006 | 0.990 ± 0.007 | 0.996 ± 0.006 | 0.997 ± 0.004 | berabere | berabere | berabere |
| car | 1728 | 0.992 ± 0.006 | 0.989 ± 0.008 | 0.990 ± 0.007 | 0.982 ± 0.012 | berabere | berabere | berabere |
| steel-plates | 1941 | 0.799 ± 0.025 | 0.795 ± 0.021 | 0.790 ± 0.025 | 0.786 ± 0.025 | berabere | berabere | berabere |
| breast-w | 699 | 0.964 ± 0.015 | 0.953 ± 0.016 | 0.956 ± 0.015 | 0.966 ± 0.014 | berabere | berabere | berabere |
| credit-approval | 690 | 0.862 ± 0.027 | 0.867 ± 0.024 | 0.867 ± 0.023 | 0.862 ± 0.027 | berabere | berabere | berabere |
| bodyfat | 252 | 0.961 ± 0.024 | 0.952 ± 0.040 | 0.953 ± 0.026 | 0.963 ± 0.024 | berabere | berabere | berabere |
| space_ga | 3107 | 0.760 ± 0.016 | 0.669 ± 0.026 | 0.699 ± 0.029 | 0.703 ± 0.028 | kazandı | kazandı | kazandı |
| abalone | 4177 | 0.577 ± 0.036 | 0.530 ± 0.039 | 0.550 ± 0.039 | 0.547 ± 0.040 | kazandı | kazandı | kazandı |
| wine_quality | 6497 | 0.511 ± 0.026 | 0.448 ± 0.022 | 0.475 ± 0.030 | 0.462 ± 0.024 | kazandı | kazandı | kazandı |

## ZANEDUSCV'nin rakiplere karsi sonucu (p < 0.05)

| Rakip | kazandı | berabere | kaybetti |
| --- | --- | --- | --- |
| XGBoost | 4 | 17 | 0 |
| LightGBM | 4 | 17 | 0 |
| CatBoost | 4 | 17 | 0 |

## Ortalama sira (1 = en iyi) ve kat basina ortalama egitim suresi

| Model | Ortalama sıra | Süre (sn) |
| --- | --- | --- |
| ZANEDUSCV | 1.74 | 7.95 |
| XGBoost | 3.33 | 0.47 |
| LightGBM | 2.9 | 0.91 |
| CatBoost | 2.02 | 9.5 |
