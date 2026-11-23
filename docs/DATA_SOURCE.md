# Fuente de datos

## Origen

- **Dataset:** UNSW-NB15, creado en el Cyber Range Lab de UNSW Canberra con el generador IXIA
  PerfectStorm (tráfico normal real mezclado con ataques sintéticos contemporáneos de 2015).
- **Página oficial:** <https://research.unsw.edu.au/projects/unsw-nb15-dataset> (consultada el
  15 de noviembre de 2026).
- **Descarga:** la página enlaza una carpeta de SharePoint de UNSW. Los archivos se descargaron
  manualmente desde ahí. Esa carpeta **no es un enlace de descarga automatizable** (es una página
  web, no un CSV directo), por eso la entrega incluye los CSV dentro del ZIP en lugar de un script
  de descarga.

## Archivos usados

Los valores exactos (bytes, SHA-256, filas, columnas y tipos) se regeneran con
`python proyecto_final.py --stage audit` y quedan en `results/data_manifest.json`.

| Archivo en `data/raw/` | Filas | Columnas | SHA-256 |
|---|---|---|---|
| `UNSW_NB15_training-set.csv` | 175,341 | 45 | `bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa` |
| `UNSW_NB15_testing-set.csv` | 82,332 | 45 | `734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559` |
| `NUSW-NB15_features.csv` (diccionario; el nombre viene así de origen) | 49 variables | — | `c55f19cceebb6360dc50f44f8a5f246ccefbcf8a6c604ac1ad46e643869cafce` |

Los conteos coinciden con los que describe la página oficial para cada partición, así que no hubo
que renombrar ni invertir archivos.

## Diferencias entre el diccionario y las particiones

El diccionario describe la versión completa (49 variables). Las particiones tienen 45 columnas:

- **No están en las particiones:** `srcip`, `sport`, `dstip`, `dsport`, `stime`, `ltime`.
- **Están en las particiones y no en el diccionario:** `id` (número de fila) y `rate`.
- **Cambian de nombre:** `smeansz`→`smean`, `dmeansz`→`dmean`, `res_bdy_len`→`response_body_len`,
  `sintpkt`→`sinpkt`, `dintpkt`→`dinpkt`.

Predictores efectivos: **42** (39 numéricos y `proto`, `service`, `state`). Se excluyen `id`,
`label` y `attack_cat`.

## Condiciones de uso

La página oficial indica: «Free use of the UNSW-NB15 dataset for academic research purposes is
hereby granted in perpetuity. Use for commercial purposes should be agreed by the authors.» Los
autores conservan sus derechos de autor. Este proyecto es académico; los datos se incluyen en la
entrega y una muestra pequeña (`data/demo/`) acompaña a la app, siempre con la cita de origen.

## Cómo citar

La página pide citar, entre otros, estos dos artículos de Moustafa y Slay (se comprobaron autores,
título, sede y año contra la página oficial; el DOI sale de los enlaces que ella ofrece; conviene
verificar volumen y páginas del segundo en la editorial antes de entregar):

1. Moustafa, N., y Slay, J. (2015). *UNSW-NB15: a comprehensive data set for network intrusion
   detection systems (UNSW-NB15 network data set)*. Military Communications and Information Systems
   Conference (MilCIS), IEEE. <https://doi.org/10.1109/MilCIS.2015.7348942>
2. Moustafa, N., y Slay, J. (2016). *The evaluation of Network Anomaly Detection Systems:
   Statistical analysis of the UNSW-NB15 data set and the comparison with the KDD99 data set*.
   Information Security Journal: A Global Perspective, 25(1–3), 18–31.
   <https://doi.org/10.1080/19393555.2015.1125974>

## Si faltan los archivos

`proyecto_final.py` se detiene con un mensaje que nombra el archivo ausente. Hay que descargar
`UNSW_NB15_training-set.csv` y `UNSW_NB15_testing-set.csv` desde la carpeta «Training and Testing
Sets» del enlace oficial y colocarlos en `data/raw/` sin editarlos. No se necesitan los cuatro CSV
grandes (`UNSW-NB15_1.csv` a `_4.csv`) ni los PCAP.
