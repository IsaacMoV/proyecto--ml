# Auditoría de datos (generada por `--stage audit`)

| Archivo | Filas | Columnas | Bytes | SHA-256 |
|---|---|---|---|---|
| UNSW_NB15_training-set.csv | 175341 | 45 | 32293018 | `bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa` |
| UNSW_NB15_testing-set.csv | 82332 | 45 | 15380800 | `734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559` |
| NUSW-NB15_features.csv | — | — | 4044 | `c55f19cceebb6360dc50f44f8a5f246ccefbcf8a6c604ac1ad46e643869cafce` |

## Partición train

- Filas: 175341; faltantes: 0; infinitos: 0; negativos: ninguno.
- Balance `label`: {0: 56000, 1: 119341} (proporción de ataque 0.6806).
- Familias: {'Normal': 56000, 'Generic': 40000, 'Exploits': 33393, 'Fuzzers': 18184, 'DoS': 12264, 'Reconnaissance': 10491, 'Analysis': 2000, 'Backdoor': 1746, 'Shellcode': 1133, 'Worms': 130}.
- Conflictos `label` vs `attack_cat`: 0.
- Cardinalidad categóricas: {'proto': 133, 'service': 13, 'state': 9}; `service == '-'`: 94168 (categoría válida según el diccionario, no faltante).
- Indicadoras: {'is_ftp_login': {0: 172774, 1: 2545, 2: 6, 4: 16}, 'is_sm_ips_ports': {0: 172579, 1: 2762}}.
- AUC de `id` como predictor de `label`: 0.9502 (por eso se excluye).
- Duplicados de predictores: 74301 filas repetidas, 101040 grupos únicos, 229 grupos con conflicto de `label`, 1772 con conflicto de familia.

## Partición test

- Filas: 82332; faltantes: 0; infinitos: 0; negativos: ninguno.
- Balance `label`: {0: 37000, 1: 45332} (proporción de ataque 0.5506).
- Familias: {'Normal': 37000, 'Generic': 18871, 'Exploits': 11132, 'Fuzzers': 6062, 'DoS': 4089, 'Reconnaissance': 3496, 'Analysis': 677, 'Backdoor': 583, 'Shellcode': 378, 'Worms': 44}.
- Conflictos `label` vs `attack_cat`: 0.
- Cardinalidad categóricas: {'proto': 131, 'service': 13, 'state': 7}; `service == '-'`: 47153 (categoría válida según el diccionario, no faltante).
- Indicadoras: {'is_ftp_login': {0: 81654, 1: 674, 2: 4}, 'is_sm_ips_ports': {0: 81416, 1: 916}}.
- AUC de `id` como predictor de `label`: 0.2751 (por eso se excluye).
- Duplicados de predictores: 28386 filas repetidas, 53946 grupos únicos, 6 grupos con conflicto de `label`, 575 con conflicto de familia.

## Entre particiones

- Filas de test cuyos predictores aparecen en train: 8541 (10.37%); de ellas 7069 son ataque y 524 tienen en train alguna etiqueta distinta.
- Categorías solo presentes en test: {'proto': [], 'service': [], 'state': ['ACC', 'CLO']}.
- Conteos coinciden con la fuente oficial: {'train': True, 'test': True}.

## Diccionario

- {'variables_en_diccionario': 49, 'en_diccionario_pero_no_en_particiones': ['dsport', 'dstip', 'ltime', 'sport', 'srcip', 'stime'], 'en_particiones_pero_no_en_diccionario': ['id', 'rate'], 'renombradas_diccionario_a_particion': {'smeansz': 'smean', 'dmeansz': 'dmean', 'res_bdy_len': 'response_body_len', 'sintpkt': 'sinpkt', 'dintpkt': 'dinpkt'}, 'nota': 'El diccionario describe la versión completa (49 variables); las particiones omiten IP, puertos y marcas de tiempo, y añaden id y rate.'}
