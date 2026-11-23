# Auditoría de data leakage — Sentinel

Fecha: 16 de noviembre de 2026. Alcance: todo el recorrido de los datos, del CSV a la demo.
No se ejecutó `tune`, `freeze` ni `evaluate` del proyecto. No se modificó ningún archivo fuera de
`auditoria_leakage/` (132 archivos con el mismo SHA-256 antes y después: `evidencia/comparacion_hashes.txt`).

## 0. Respuestas cortas

1. **¿Hay alguna fuga confirmada?** No se encontró ninguna fuga directa (etiqueta en X, ajuste con filas de
   validación o test, selección con test). Sí hay **contaminación por coincidencias** ya declarada (8,541 filas de
   test con predictores presentes en training), un **defecto real pero de alcance limitado** en el early stopping
   del MLP, y **una omisión de declaración** en el reporte (ablación añadida después de evaluar test).
2. **¿Qué se verificó de verdad?** Con datos y artefactos reales: particiones, folds de los seis perfiles,
   coincidencias por igualdad exacta, estadísticas aprendidas por los 18 pipelines guardados, reajuste del campeón
   solo con desarrollo (reproduce sus scores bit a bit), cuatro filas de validación cruzada, espacios de búsqueda,
   campeón y umbrales recalculados solo con validación, cronología. Con fixtures sintéticos: qué filas recibe cada
   `fit`, remuestreo, selección de variables, independencia respecto a las etiquetas de test, app sin ajustes.
3. **¿Qué dudas quedan?** El código que produjo los experimentos no se conserva byte a byte (cinco módulos cambiaron
   después); once de los quince modelos no se reajustaron para comprobarlos; la independencia entre particiones más
   allá de la igualdad exacta no es verificable porque faltan IP, puertos y tiempos; la definición exacta de las
   ventanas de las variables `ct_*` no pudo consultarse en el artículo original.
4. **¿Qué métricas valen?** Las de la prueba oficial valen como *desempeño en el benchmark UNSW-NB15 para
   clasificación de flujos terminados*, no como estimación en otra red. Las de validación son optimistas (umbral y
   campeón se eligieron ahí). Las de validación cruzada son el máximo de varias configuraciones.
5. **¿Hace falta reentrenar?** No. Basta con documentar limitaciones y añadir dos declaraciones al reporte (§8).
   Reentrenar el MLP con la corrección es opcional y no cambiaría el campeón.

La conclusión no es «libre de leakage»: es que **no se encontró fuga en lo que se pudo comprobar**, y se dice qué
quedó sin comprobar.

## 1. Evidencia preservada y límites de la reconstrucción

- `evidencia/hashes_antes.json` y `hashes_despues.json`: SHA-256 de modelos, `frozen.json`, particiones,
  configuración, resultados, datos, código, documentos y ZIP.
- **Código actual frente a código histórico.** El proyecto no es un repositorio Git. Por fecha de modificación:

| Módulo | Última modificación | ¿Es el que corrió la búsqueda final (15 nov, 21:00–23:06)? |
|---|---|---|
| `src/preprocessing.py` | 15 nov 20:54:47 | Sí (anterior a la búsqueda) |
| `src/evaluation.py` (métricas, regla de umbral) | 15 nov 20:48:28 | Sí |
| `src/validation.py` | 15 nov 20:47:37 | Sí |
| `src/models.py` | 15 nov 23:35:59 | **No**: cambió 78 s después de evaluar test (D26) |
| `src/data.py`, `src/experiments.py` | 16 nov 20:57–20:58 | **No**: reescritos en la revisión |
| `src/inference.py`, `src/reporting.py` | 16 nov | **No** |

  Las fechas de modificación son indicio, no prueba. Lo que no se puede reconstruir se suple con comprobaciones de
  comportamiento (§4): si el código actual, con los datos y la semilla guardados, reproduce exactamente los
  artefactos históricos, la diferencia de código no afecta a esos artefactos.
- **No verificable:** qué cambió en `preprocessing.py` entre su creación (20:47:37) y las 20:54:47, intervalo en el
  que ya existía la auditoría de datos que había leído test (20:50:21). Ver H9.
- **`artifacts/folds_final_5f.npz` no conserva sus bytes originales:** se reescribió el 16 nov a las 20:46:32, cuando
  se relanzó `evaluate` por accidente (`dev_data` guarda los folds en cada llamada). Su contenido sí es el original
  en el sentido que importa: se regenera idéntico con la semilla y coincide con las filas históricas de CV (§4).

## 2. Recorrido de los datos: qué aprende de qué

Líneas del código actual. «dev» = 140,273 filas de desarrollo; «val» = 35,068 de validación de decisión.

| Etapa | Archivo y función | Recibe | Aprende / decide | Sobre qué filas | Dónde se reutiliza |
|---|---|---|---|---|---|
| Lectura | `data.py: read_csv` 66–71, `load_split` 74–82 | CSV completo, 45 columnas | Nada. Exige el esquema exacto | — | Todo |
| Auditoría | `validation.py: run_audit` 88–117 | training **y test**, con etiquetas | Nada que entre al modelo: conteos, duplicados, coincidencias, categorías solo en test | training y test | `results/audit.*`, reporte |
| Grupos | `data.py: predictor_hash` 93–95 | 42 predictores | Identificador de fila por valores de predictores (sin etiquetas) | las filas que se le pasan | particiones, folds, coincidencias |
| Partición | `data.py: get_splits` 125–160 | training completo; `attack_cat` para estratificar | Índices dev/val (`StratifiedGroupKFold`, primer fold de 5) | training | `artifacts/splits.npz` |
| EDA | `reporting.py: run_eda` 32–131 | training; distribuciones solo con dev | Figuras y resumen. Balance de clases y nº de faltantes: training completo | dev (y conteos de training) | reporte |
| Decisiones de diseño | `preprocessing.py`, `models.py`, `configs/default.yaml` | — | log1p, `min_frequency=20`, espacios de búsqueda, presupuestos | fijadas a mano; los presupuestos, con piloto y benchmark (muestra de dev) | todos los pipelines |
| Muestra y folds | `data.py: dev_data` 177–194, `make_folds` 163–166 | dev | Muestra estratificada (perfiles pequeños) y folds agrupados | dev | búsqueda, ablaciones |
| Imputación | `preprocessing.py: make_preprocessor` 76–93 (`SimpleImputer`) | numéricas / categóricas | Medianas; constante «desconocido» | train de cada fold; dev en el ajuste final | dentro del pipeline |
| log1p + escala | ídem (`FunctionTransformer`, `StandardScaler`) | numéricas | Media y varianza (log1p no aprende) | ídem | ídem |
| One-hot | ídem (`OneHotEncoder`, `min_frequency`) | `proto`, `service`, `state` | Categorías y cuáles son infrecuentes | ídem | ídem |
| Categorías nativas | `preprocessing.py: CategoryCaster` 30–46 | categóricas | Niveles | ídem | HistGB |
| Selección de variables | `preprocessing.py: TopKColumns` 49–73 | 42 predictores + y | 20 columnas (importancias de ExtraTrees) | train de cada fold | solo la ablación |
| Remuestreo | `experiments.py: run_ablations` 185–235 (`RandomOverSampler` en `ImbPipeline`) | train del fold | Filas duplicadas de la clase minoritaria | train de cada fold | solo la ablación |
| Pesos de clase | hiperparámetro `class_weight` | y | Pesos por frecuencia | train de cada fold | estimador |
| Early stopping | `models.py` 73–77 (`MLPClassifier(early_stopping=True)`) | train del fold ya transformado | Época de parada, con un 10 % interno **no agrupado** | dentro del train del fold | solo MLP (H5) |
| Búsqueda | `experiments.py: run_search` 100–168, `_cv_row` 87–97 | dev, X = 42 predictores | AP medio por configuración | folds comunes de dev | `search_*.csv` |
| Hiperparámetros | `experiments.py: best_configs` 171–180 | tabla de búsqueda | Mejor configuración por modelo | CV en dev | congelación |
| Ajuste final | `experiments.py: freeze` 262–350 (fit en 280) | dev | 15 pipelines binarios, 3 multiclase | **dev completo** | `artifacts/final/models/` |
| Umbral | `evaluation.py: choose_threshold` 43–55 (llamada en `freeze` 286) | scores y etiquetas de val | Umbral por modelo (máx. F1 de ataque) | val | `frozen.json`, evaluación, app |
| Campeón | `freeze` 307–312 | AP en val, latencia, tamaño | Gradient Boosting | val | `champion.joblib` |
| Importancias | `freeze` 315–319 | campeón, val | Importancia por permutación | val | reporte, app |
| Referencia local | `freeze` 339–341 | dev, clase normal | Mediana/moda del tráfico normal | dev | página «Explicar» |
| Calibración | — | — | No existe | — | — |
| Evaluación | `experiments.py: evaluate` 377–454 | test, lo congelado | Nada: solo puntúa | test (una vez) | `metrics_final.csv`, predicciones |
| Demo | `experiments.py: build_demo_data` 457–495 | test sin coincidencias, **con etiquetas** para armar escenarios | Selección de filas con semilla | test, después de evaluar | `data/demo/` |
| App | `inference.py: validate_frame` 72–127, `predict_frame` 130–135; `app.py` 189–190 | registros de demo o CSV | Nada: separa etiquetas y predice | — | pantalla |

## 3. Predictores y etiquetas

| Comprobación | Tipo | Resultado |
|---|---|---|
| `label`, `attack_cat` e `id` fuera de los 42 predictores de los 18 pipelines guardados | real | Pasa (`02`, 18 de 18) |
| La búsqueda binaria y la multiclase solo reciben los 42 predictores y solo filas de desarrollo | sintético, sobre `run_search` real | Pasa (`test_busqueda_binaria_y_multiclase_…`) |
| Cambiar `label`, `attack_cat` e `id_test` en los registros de demo no cambia X ni los scores | real | Pasa |
| Permutar el orden de las filas permuta los scores igual (el orden no es predictor) | real | Pasa |
| Scores guardados alineados con `id` y `label` del CSV (validación y test) | real | Pasa (`02`, `03`) |
| Esquema del pipeline == esquema al predecir | real | Pasa. En HistGB el esquema lo registra el estimador final, no `CategoryCaster` |

Notas: `id` es el número de fila de cada CSV (1..n en ambos) y está ordenado por clase: el CSV de test tiene solo
5 rachas de `label`. No se usa como predictor ni para unir archivos. Selecciones por posición (`iloc`) se hacen
sobre el mismo `DataFrame` del que salen X e y, y los folds se regeneran idénticos, así que etiqueta y observación
siguen alineadas.

**Variable dominante: `sttl`.** No es una fuga de etiqueta: es el TTL IP observado, disponible desde el primer
paquete. Pero es un rasgo del banco de pruebas: en desarrollo, `sttl = 31` es siempre normal y `sttl = 254` es
ataque en el 90.2 % de los casos. Una regla de una sola variable aprendida en desarrollo acierta el **92.3 % en
validación** y el **76.6 % en test**, donde `sttl = 254` es ataque solo en el 72.2 % (cifras de test descriptivas,
posteriores a la evaluación). Explica buena parte de la caída de especificidad en test y es una limitación de
generalización (H4).

## 4. Particiones y artefactos (datos reales)

`scripts/01` (25 de 25) y `scripts/02` (116 de 116).

- **Hash ⇔ igualdad exacta:** 153,684 combinaciones de predictores distintas en training ∪ test y 153,684 hashes
  distintos. No hay colisiones.
- **Desarrollo / validación:** disjuntos, cubren el CSV, 0 grupos de duplicados cruzan; prevalencias 0.68062 y 0.68062.
- **Folds:** smoke 2f, pilot 3f, benchmark 3f, final 3f (multiclase), final 5f y quick 2f. En los seis: filas ⊂
  desarrollo, 0 filas y 0 grupos de validación, 0 grupos cruzan folds, y muestra y folds se regeneran idénticos.
- **Con qué filas se ajustó lo guardado:**
  - Medias y varianzas de los escaladores guardados = las de desarrollo (diferencia < 1e-9) y ≠ las de training
    completo (0.006) y training + test (0.36).
  - Categorías aprendidas = las de desarrollo: no incluyen `PAR` (solo en validación) ni `ACC`, `CLO` (solo en test).
  - Los estimadores que conservan el dato registran 140,273 filas de ajuste (GNB, k-NN, árbol, Extra Trees,
    AdaBoost, Gradient Boosting, SGD); el MLP, el 90 % de esa cifra.
  - **El campeón reajustado solo con desarrollo y con el código actual reproduce los scores del artefacto en
    validación con diferencia 0** (113 s), y su umbral. Igual árbol, Naive Bayes y Dummy. Control: el árbol
    reajustado con desarrollo + validación difiere en hasta 0.95.
  - La CV de Dummy, Naive Bayes, árbol y regresión logística con los folds guardados reproduce la fila histórica
    con diferencia 0.
  - El muestreo actual reproduce, en orden, las 129 configuraciones históricas de los 15 modelos.
  - Sin evidencia directa de filas (solo esquema y preprocesador): Random Forest, HistGB, XGBoost, LightGBM,
    regresión logística, SVM lineal y los tres multiclase. No se reajustaron.
- **Predecir no reaprende:** el pickle de los 18 pipelines es idéntico antes y después de puntuar validación y test.

### Coincidencias train–test

Cómo se calculó: una fila de test «coincide» si sus 42 predictores son idénticos, valor a valor, a los de alguna
fila del CSV training completo. No intervienen `label`, `attack_cat` ni `id`. Se recalculó con una unión exacta
sobre las 42 columnas, sin hash: **8,541 filas (10.37 %)**, las mismas que por hash.

| Categoría | Filas de test |
|---|---|
| Predictores idénticos a alguna fila de training | 8,541 (1,302 combinaciones distintas) |
| … de ellas, coinciden con desarrollo (lo que los modelos vieron) | 6,909 |
| … coinciden solo con validación | 1,632 |
| Etiqueta de test igual a la única etiqueta del grupo en training | 8,017 |
| Grupo de training con ambas etiquetas | 228 |
| Etiqueta de test opuesta a la única de training | 296 |
| Idénticas también en `label` y `attack_cat` | 4,247 |
| Intersección por `id` | Sin significado (numeración por archivo) |
| Relación por sesión, captura, host o tiempo | **No verificable**: faltan `srcip`, `sport`, `dstip`, `dsport`, `stime`, `ltime` |

## 5. Preprocesamiento, remuestreo y early stopping (mecanismos)

`tests/test_leakage_dinamico.py`, 18 pruebas, todas pasan. Son pruebas del código actual sobre datos sintéticos
(salvo las dos marcadas «real»); no sustituyen a §4.

- Un espía como primer paso del pipeline registra el índice de las filas: en `_cv_row`, cada `fit` recibe
  exactamente el entrenamiento de su fold, ninguna fila de validación ni un duplicado suyo.
- Cada fold devuelve un estimador distinto, con medianas y medias iguales a las de su entrenamiento.
- `TopKColumns` se reajusta en cada fold con solo su entrenamiento.
- Con `RandomOverSampler`, el clasificador ve el entrenamiento balanceado y, al puntuar, exactamente las filas
  originales del fold de validación.
- Control positivo: la misma comprobación de hashes sí detecta duplicados cruzados en una partición no agrupada.
- No hay clipping aprendido, eliminación por correlación ni PCA en el código.

**Early stopping del MLP (H5).** `MLPClassifier(early_stopping=True)` aparta un 10 % con `train_test_split`
estratificado y sin grupos. Repitiendo esa llamada sobre desarrollo, el **47.4 %** de las filas de la validación
interna tiene un duplicado exacto en el entrenamiento interno. Alcance:

- Afecta solo a la señal que decide cuándo parar el MLP. La partición interna sale del entrenamiento del fold, así
  que **no contamina el fold externo, la validación de decisión ni test** (comprobado con el espía).
- Exploración en 30,000 filas de desarrollo, 3 folds: AP 0.99453 (proyecto) frente a 0.99466 (parada agrupada).
  Una semilla; no muestra un efecto apreciable.
- El MLP no es el campeón ni está entre los empatados.
- Corrección probada en `correccion/mlp_agrupado.py` (no aplicada). Aplicarla exigiría repetir búsqueda,
  congelación y evaluación del MLP; sus cifras actuales dejarían de corresponder al código, las de los demás no.

Los demás modelos no tienen partición interna: HistGB con `early_stopping=False`; Gradient Boosting, SGD, XGBoost y
LightGBM sin parada temprana. No hay calibración.

## 6. Selección, umbral y uso de test

Cronología (`evidencia/05_cronologia.json`; UTC salvo que se diga):

| Momento | Hecho | Fuente |
|---|---|---|
| 15 nov 20:50:21 local | `audit` lee training y test | `run.log`, `audit.json` |
| 20:50:42 | Se crean las particiones | `splits.npz` |
| 02:51–03:00 | Piloto y benchmark (muestra de 30,000 de desarrollo) | timestamps de las tablas |
| 03:00:53–04:56 | Búsqueda binaria final (129 filas) | `search_binary_final.csv` |
| ~04:54–04:57 | Ablaciones de desbalance y selección | fechas de archivo |
| 04:59–05:06 | Búsqueda multiclase | tabla |
| 05:16:10 | Congelación: campeón y umbrales | `frozen.json` |
| 05:19:38–05:34:41 | **Única evaluación en test** (0 previas); después, datos de demo | `evaluation_log.json`, `run.log` |
| 05:35:59 (23:35:59 local) | Cambia `models.py` (LightGBM admite pesos de clase) | fecha de archivo |
| 05:36:22 | Se reescribe `imbalance_final.csv` con la variante nueva | fecha de archivo |
| 17 nov 02:42–02:46 | Relanzamiento accidental de `tune`, `freeze`, `evaluate`; una fila de k-NN añadida | `run.log`, tabla |

- **Hiperparámetros:** CV en desarrollo. **Campeón y umbral:** validación de decisión; recalculados aquí solo con
  `predictions_val_final.csv.gz` y coinciden en los 15 modelos. Ninguna entrada de ese cálculo procede de test.
- **Test no interviene en la congelación (mecanismo):** en un sandbox sintético, búsqueda y congelación dan los
  mismos hiperparámetros, umbrales, scores de validación y hash de cada pipeline con el test normal, con sus
  etiquetas invertidas y **sin CSV de test**. `evaluate` no ajusta nada ni modifica lo congelado.
- **El `frozen.json` evaluado es el actual:** su SHA-256 es el que anotó la evaluación. Contiene las reglas de
  campeón y umbral y la configuración; eso sí está fijado antes de test. Que las decisiones D1–D12 se *escribieran*
  antes no es verificable (`DECISIONS.md` se editó el 16 nov).
- **Fila tardía de k-NN:** `n_neighbors=21, p=2, weights=distance`, AP 0.9940, 2026-11-17T02:43:59Z. Era la tercera
  configuración del plan original, no ejecutada por presupuesto. El reporte y una prueba la excluyen por marca de
  tiempo. No cambiaría la mejor configuración (0.9952). Control verificado.
- **Ablación posterior a test:** la variante «pesos de clase» de LightGBM es CV en desarrollo y no interviene en
  campeón ni umbral: análisis posterior legítimo. **Pero el reporte no lo declara** (sí STATUS y DECISIONS). H7.
- **Selección sobre lo que se mide:** el umbral maximiza F1 en validación y el campeón se elige ahí; las cifras de
  validación son optimistas. Las medias de CV son el máximo de 2 a 12 configuraciones. Las ablaciones usan los
  mismos folds con los que se eligió la configuración. Nada de esto alcanza a test. H6.
- **Lectura repetida de las predicciones de test** (reporte, bootstrap, verificador, esta auditoría): no se decidió
  nada con ella. «Mejor AP en test: Random Forest» es descriptivo; el campeón no se cambió.

## 7. Procedencia de las características

Fuentes: diccionario oficial incluido (`data/raw/NUSW-NB15_features.csv`) y página oficial
(<https://research.unsw.edu.au/projects/unsw-nb15-dataset>), que dice que las 49 variables salen de Argus, Bro-IDS y
doce algoritmos propios, y que «a partition from this dataset was configured as a training set and testing set»,
sin explicar cómo se muestreó. El artículo de 2015 no se pudo consultar: lo que dependa de él queda como no
verificable.

| Variables | Disponibilidad | Base |
|---|---|---|
| `proto`, `sttl`, `is_sm_ips_ports` | Al iniciar la conexión | Diccionario |
| `swin`, `dwin`, `stcpb`, `dtcpb`, `synack`, `ackdat`, `tcprtt`, `dttl` | Tras el handshake o la primera respuesta | Diccionario |
| `dur`, `sbytes`, `dbytes`, `spkts`, `dpkts`, `sloss`, `dloss`, `sload`, `dload`, `smean`, `dmean`, `sjit`, `djit`, `sinpkt`, `dinpkt`, `state`, `service` | **Al finalizar el flujo** (totales y promedios del registro) | Diccionario |
| `trans_depth`, `response_body_len`, `is_ftp_login`, `ct_ftp_cmd`, `ct_flw_http_mthd` | Al finalizar la transacción de aplicación; el alcance de los dos conteos es ambiguo | Diccionario |
| `ct_state_ttl` | Al finalizar: recodifica `state` y rangos de TTL | Diccionario |
| `ct_srv_src`, `ct_srv_dst`, `ct_dst_ltm`, `ct_src_ltm`, `ct_src_dport_ltm`, `ct_dst_sport_ltm`, `ct_dst_src_ltm` | **Dependen de una ventana de 100 conexiones** «according to the last time». Si la ventana es solo pasada: no verificable | Diccionario |
| `rate` | No está en el diccionario. Empíricamente, (spkts + dpkts − 1)/dur en el 100 % de las filas con dur > 0: al finalizar | Inferencia de esta auditoría |

Consecuencias:

- El momento de predicción coherente con estas variables es **el flujo ya terminado**. Bajo esa definición, que las
  variables sean de fin de flujo no es leakage. No está demostrado que el modelo sirva para detección durante una
  conexión, y no debe afirmarse.
- Las ventanas `ct_*` se calcularon sobre la captura completa antes de partir en training y test, con direcciones
  IP que las particiones no incluyen. Un registro de test puede llevar conteos en los que participaron conexiones
  de training y viceversa. No se puede medir ni recalcular: **no verificable**, y es una fuente plausible de
  dependencia entre particiones (H3).
- La etiqueta en vivo de la app («inferencia en vivo») describe que la predicción se ejecuta en el momento sobre
  registros reproducidos, no detección en vivo. Conviene aclararlo (H12).

## 8. Duplicados y dependencia: sensibilidad con predicciones guardadas

`scripts/03`. Son cortes descriptivos del test ya examinado, no un holdout nuevo. Criterio de casi-duplicado fijado
antes de ejecutar: categóricas iguales y numéricas iguales redondeadas a 2 (N2) o 1 (N1) cifras significativas
frente a cualquier fila de training. Una corrección técnica posterior, declarada en el script: N1 se une con N2
para que los niveles queden anidados (afecta a 2 filas).

Campeón, umbral de validación:

| Corte de test | n | Accuracy | F1 macro | FPR | ROC-AUC | AP |
|---|---|---|---|---|---|---|
| Oficial completo | 82,332 | 0.8725 | 0.8663 | 0.2682 | 0.9829 | 0.9872 |
| Sin coincidencias exactas | 73,791 | 0.8645 | 0.8611 | 0.2655 | 0.9802 | 0.9833 |
| Sin exactas ni N2 | 73,601 | 0.8644 | 0.8609 | 0.2663 | 0.9801 | 0.9833 |
| Sin exactas ni N1 | 65,190 | 0.8506 | 0.8500 | 0.2647 | 0.9757 | 0.9751 |
| Solo coincidencias exactas | 8,541 | 0.9411 | 0.8808 | 0.3336 | 0.9988 | 0.9998 |
| … con etiqueta coherente con training | 8,017 | 0.9920 | 0.9807 | 0.0649 | 1.0000 | 1.0000 |
| … con etiqueta distinta o mixta | 524 | 0.1622 | 0.1507 | 0.8543 | 0.3355 | 0.0447 |

Lectura: las coincidencias exactas inflan las cifras oficiales en unas milésimas de AP y media centésima de F1
macro; la evaluación «sin coincidencias» ya publicada se reproduce exactamente. Quitar además los registros casi
idénticos (N1) baja la accuracy a 0.851 y el AP a 0.975: la dependencia no se agota en la igualdad exacta. Las 524
filas con etiqueta contradictoria son ruido que ningún modelo puede acertar. La FPR apenas se mueve: el problema de
falsas alarmas no viene de los duplicados.

**Control con etiquetas barajadas** (`scripts/04`, 20,000 filas de desarrollo, 3 folds, 25 s): con etiquetas
barajadas, ROC-AUC entre 0.500 y 0.509 y AP entre 0.678 y 0.687 (prevalencia 0.681) en regresión logística, árbol,
HistGB y el campeón; con etiquetas reales, ROC-AUC ≥ 0.98. Control positivo: con una etiqueta aleatoria por grupo
de duplicados, un árbol que memoriza da ROC-AUC 0.655 con folds no agrupados y 0.494 con los agrupados. Es un
diagnóstico: no detecta, por ejemplo, selección adaptativa con test.

## 9. Tabla de hallazgos

Severidad: alta = invalida una cifra reportada; media = cambia su interpretación; baja = no cambia cifras.

| # | Hallazgo | Estado | Ubicación | Evidencia | Severidad y alcance | Acción |
|---|---|---|---|---|---|---|
| H1 | 8,541 filas de test con predictores idénticos a training (6,909 a desarrollo) | Contaminación por coincidencias | CSV oficiales; `experiments.py` 395 | `01`, `03`: AP 0.9872 → 0.9833, F1 macro 0.8663 → 0.8611 | Media. Todas las cifras de test de los 15 modelos | Ya declarado. Mantener ambas cifras; añadir el desglose de §4 |
| H2 | Registros casi idénticos entre particiones | Contaminación por coincidencias o dependencia (exploratorio) | CSV oficiales | `03`: sin exactas ni N1, accuracy 0.851, AP 0.975 | Media. Cifras de test | Declarar como sensibilidad exploratoria |
| H3 | Variables `ct_*` calculadas con ventanas sobre la captura completa; sin IP ni tiempos | No verificable con la evidencia disponible | Dataset; diccionario 41–47 | §7 | Media. Independencia train–test | Declarar. No afirmar independencia entre capturas |
| H4 | `sttl` es un rasgo del banco de pruebas y cambia entre particiones | Limitación de generalización | Dataset | Regla de una variable: 92.3 % en validación, 76.6 % en test | Media. Todo el proyecto; explica la FPR en test | Declarar en discusión y defensa |
| H5 | Early stopping del MLP con partición interna no agrupada (47.4 % con gemelo) | Riesgo de sesgo de selección | `models.py` 73–77 | `01`, `06`, pruebas `test_mlp_*` | Baja. Solo la parada del MLP; no fold externo ni test; MLP no es campeón | Declarar. Corrección opcional en `correccion/` |
| H6 | Umbral y campeón elegidos y medidos en la misma validación; CV = mejor de varias; ablaciones en los folds de selección | Riesgo de sesgo de selección | `experiments.py` 171–180, 286, 307–312 | §6 | Baja. Cifras de validación y CV; no test | Ya declarado en parte; precisar que validación también es optimista |
| H7 | Variante «pesos de clase» de LightGBM añadida después de evaluar test, sin declararlo en el reporte | Riesgo de sesgo de selección (análisis posterior no declarado) | `results/imbalance_final.csv` (23:36:22), tabla 7 del reporte | `05` | Baja. Una fila de la tabla 7; no campeón ni umbral | **Añadir la declaración al reporte** |
| H8 | Código de `data.py`, `experiments.py`, `models.py` posterior a los experimentos | No verificable con la evidencia disponible (byte a byte) | `src/` | §1; suplido por reajuste del campeón, 4 filas de CV y 129 configuraciones reproducidas | Baja para el campeón; sin comprobar por reajuste en 11 modelos | Declarar. Versionar el código a partir de ahora |
| H9 | `audit` leyó test antes de entrenar y `preprocessing.py` cambió después | No verificable con la evidencia disponible | `validation.py` 88–117 | §1 | Baja. Tolerar categorías desconocidas estaba exigido de antemano | Declarar |
| H10 | Cómo se muestreó la partición oficial no está documentado; test ordenado por clase | No verificable con la evidencia disponible | Página oficial | §7; 5 rachas de `label` en test | Media. Interpretación de test como «otra red» | Declarar |
| H11 | `dev_data` reescribe el archivo de folds en cada llamada, también en `evaluate` | Riesgo para la evidencia, no fuga | `data.py` 193 | `folds_final_5f.npz` del 16 nov; contenido regenerable | Baja | Escribir solo si no existe |
| H12 | «Inferencia en vivo» puede leerse como detección en vivo | Limitación de generalización (redacción) | `app.py` 152 | §7 | Baja | Aclarar: flujos ya terminados |
| C1 | Etiquetas e `id` fuera de X; esquema coherente | Control verificado | §3 | 18 pipelines; pruebas | — | — |
| C2 | Particiones y folds aislados por grupos en los seis perfiles | Control verificado | §4 | `01` | — | — |
| C3 | Preprocesamiento, selección y remuestreo solo con el entrenamiento del fold | Control verificado (mecanismo) y estadísticas de lo guardado = desarrollo (real) | §4, §5 | `02`, pruebas | — | — |
| C4 | Campeón ajustado solo con desarrollo | Control verificado | §4 | Reajuste con diferencia 0 | — | — |
| C5 | Campeón y umbral elegidos sin test; una sola evaluación | Control verificado | §6 | `02`, `05`, sandbox | — | — |
| C6 | Fila tardía de k-NN excluida por fecha | Control verificado | §6 | `02`, prueba del proyecto | — | — |
| C7 | Demo y app solo infieren; demo sin coincidencias con training | Control verificado | §3 | pruebas «real»; 0 coincidencias | — | — |

## 10. Qué conserva validez

- **Prueba oficial (AP 0.9872, F1 macro 0.8663, recall 0.9873, FPR 0.2682):** válida como resultado del benchmark
  con las particiones oficiales, para un modelo y un umbral fijados antes de mirarla. Incluye un 10.4 % de
  registros con predictores vistos; la cifra sin ellos (AP 0.9833, F1 macro 0.8611) es la referencia prudente.
  Ninguna de las dos estima el desempeño en otra red, en otro año ni durante una conexión.
- **Validación (F1 macro 0.9432, FPR 0.1039):** optimista; sirve para explicar la selección, no como estimación.
- **Validación cruzada:** comparación relativa entre modelos bajo los mismos folds; no es un desempeño esperado.
- **Ablaciones:** comparaciones internas en desarrollo; la variante de LightGBM es posterior a test.
- **Multiclase:** mismas garantías de partición; 1,772 grupos de training tienen familias en conflicto.
- **Métricas de la demo:** muestra de test sin coincidencias; ilustrativas.

## 11. Redacción propuesta para la sección metodológica del reporte

> **Control de fugas y sus límites.** Se excluyeron de los predictores `label`, `attack_cat` e `id`. Todo lo que
> aprende de los datos (imputación, escalamiento, categorías, selección de variables y remuestreo) se ajusta dentro
> del pipeline con las filas de entrenamiento de cada fold. Las particiones internas agrupan los registros con
> predictores idénticos, de modo que un duplicado nunca queda a ambos lados. Los hiperparámetros se eligieron por
> validación cruzada en desarrollo; el modelo y el umbral, en un conjunto de validación; la partición de prueba se
> evaluó una sola vez, después de congelar. Una auditoría posterior comprobó con los artefactos guardados que el
> modelo elegido se reproduce exactamente reajustándolo solo con desarrollo, y no encontró fugas directas.
>
> Esa comprobación tiene límites que afectan a la lectura de los resultados. (1) El 10.4 % de la partición de prueba
> (8,541 filas) tiene predictores idénticos a algún registro de entrenamiento; sin ellas el AP pasa de 0.9872 a
> 0.9833 y el F1 macro de 0.8663 a 0.8611, y al excluir además registros casi idénticos, a 0.975 y 0.850
> (análisis exploratorio). (2) Las particiones oficiales no incluyen direcciones ni marcas de tiempo, y siete
> variables se calcularon con ventanas de 100 conexiones sobre la captura completa: no es posible verificar que
> entrenamiento y prueba sean independientes más allá de la igualdad exacta. (3) Las variables describen flujos ya
> terminados; los resultados no se extienden a la detección durante una conexión. (4) `sttl`, la variable más
> influyente, refleja la configuración del banco de pruebas: una regla basada solo en ella acierta el 92 % en
> validación y el 77 % en prueba. (5) Las cifras de validación son optimistas, porque el umbral y el modelo se
> eligieron con ese conjunto. (6) El perceptrón multicapa usa una parada temprana cuya partición interna no agrupa
> duplicados; afecta solo a su criterio de parada y no al modelo elegido. (7) La variante con pesos de clase de
> LightGBM (tabla 7) se añadió después de evaluar la prueba; es validación cruzada en desarrollo y no intervino en
> ninguna decisión. (8) El código no estaba bajo control de versiones durante los experimentos; la correspondencia
> entre el código entregado y los resultados se comprobó por reproducción para el modelo elegido y cuatro
> configuraciones, no para todos los modelos.

## 12. Qué no se hizo

- No se reajustaron Random Forest, Extra Trees, HistGB, AdaBoost, k-NN, MLP, SGD, SVM lineal, regresión logística
  (ajuste final), XGBoost, LightGBM ni los multiclase para comprobarlos uno a uno.
- No se repitió la búsqueda, la congelación ni la evaluación.
- No se consultó el artículo original de Moustafa y Slay (2015).
- No se analizó similitud con distancias (vecinos más cercanos); solo el criterio de redondeo de §8.
- No se modificó el reporte, la app ni el código del proyecto: las acciones de §9 quedan propuestas.
