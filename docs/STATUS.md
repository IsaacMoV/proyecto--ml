# Estado del proyecto

Última actualización: 30 de noviembre de 2026 (auditoría contra la consigna del curso: presentación, diccionario de
variables, métricas de entrenamiento y figuras de EDA en el reporte; sin reentrenar ni volver a evaluar).

**Preparado localmente; subida a GitHub y despliegue pendientes a cargo del usuario.**

## Entorno

- Apple M1, 8 núcleos, 8 GB de RAM; macOS, arm64. Python 3.12.4 en `.venv`. Versiones en
  `requirements.txt` (demo, quick y app), `requirements-full.txt` (reproducción completa) y
  `requirements-dev.txt` (pruebas).
- El proyecto es un repositorio Git (commit inicial del 22 de noviembre de 2026). `data/raw/` y
  `results/predictions_*.csv.gz` no se versionan (`.gitignore`): en un clon hay que restaurarlos para el ZIP con datos.
- Datos en `data/raw/`: las dos particiones oficiales y el diccionario.

## Completado

| Fase | Estado | Evidencia |
|---|---|---|
| Auditoría de datos | ✅ | `results/audit.md`, `results/audit.json`, `results/data_manifest.json` |
| EDA | ✅ | 6 figuras `reports/figures/eda_*.png`, `results/eda_summary.csv` |
| Flujo mínimo (smoke) | ✅ | búsqueda, ablaciones, multiclase y congelación en segundos |
| Piloto y benchmark exploratorio | ✅ | 122 configuraciones, 16 modelos, 7 min 16 s; `results/search_binary_benchmark.csv` |
| Búsqueda final | ✅ | 129 configuraciones, 15 modelos, 5 folds, 140,273 filas; `results/search_binary_final.csv` (el archivo tiene 130 filas: ver advertencias) |
| Ablaciones | ✅ | `results/imbalance_final.csv`, `results/selection_final.csv` |
| Multiclase | ✅ | `results/search_multiclass_final.csv`, `results/metrics_multiclass.json` |
| Congelación | ✅ | `artifacts/final/frozen.json`, `champion.joblib` (0.14 MB) |
| Evaluación única en prueba | ✅ | `results/metrics_final.csv`, `results/evaluation_log.json` (0 evaluaciones previas) |
| Sensibilidad a coincidencias | ✅ | `--stage sensitivity` → `results/sensibilidad_coincidencias.csv` y `.json` (8 de 8 comprobaciones); D38 |
| Reporte | ✅ | `reports/reporte_tecnico.pdf` (21 páginas: portada propia, 10 de cuerpo con referencias y 10 de anexos; anexos G y H nuevos); versiones anteriores en `reports/historico/` |
| Presentación oral | ✅ | `presentacion/Sentinel_presentacion.pptx` (11 diapositivas, 10 min, reparto 2/3/4/1 entre los dos integrantes; guion en las notas) |
| Datos de demo | ✅ | `data/demo/demo_records.csv` (3,300 filas de prueba sin coincidencia con entrenamiento) |
| Pruebas | ✅ | `python -m pytest tests -q`: 55 pruebas (34 anteriores, 10 de la revisión en `tests/test_review.py` y 11 de sensibilidad); en un clon sin `data/raw`, 52 pasan y 3 se omiten |
| Revisión rápida | ✅ | `--stage demo` y `--stage quick`; salidas en `revision/` |
| Protección de la ejecución final | ✅ | `benchmark`, `tune` y `freeze` sobre `final` se rechazan; ejecuciones nuevas con `--run-id` |
| App con el modelo final | ✅ | arranque local sin errores; páginas probadas con `AppTest` |
| ZIP de entrega | ✅ | `entrega/sentinel_entrega.zip` (con datos) y `entrega/sentinel_entrega_sin_datos.zip`; el script verifica su contenido |
| Subida a GitHub y despliegue | ⏳ a cargo del usuario | pasos en `docs/DEPLOYMENT.md` |

## Resultados reales

Campeón: **Gradient Boosting**, umbral 0.498, elegido en validación por la regla de empate.

| Conjunto | Accuracy | F1 macro | Recall ataque | FPR | ROC-AUC | AP |
|---|---|---|---|---|---|---|
| Resustitución (140,273) | 0.9561 | 0.9488 | 0.9799 | 0.0947 | 0.9929 | 0.9966 |
| Validación (35,068) | 0.9514 | 0.9432 | 0.9773 | 0.1039 | 0.9913 | 0.9958 |
| Prueba oficial (82,332) | 0.8725 | 0.8663 | 0.9873 | 0.2682 | 0.9829 | 0.9872 |
| Prueba sin coincidencias exactas (73,791) | 0.8645 | 0.8611 | 0.9853 | 0.2655 | 0.9802 | 0.9833 |
| Sin exactas ni aproximadas, exploratorio (65,195) | 0.8506 | 0.8499 | 0.9824 | 0.2647 | 0.9756 | 0.9751 |

- Baseline en prueba: accuracy 0.5506, F1 macro 0.3551.
- Coincidencias de predictores: 8,541 filas de prueba (10.4 %) tienen sus 42 predictores idénticos a alguna fila del CSV de
  entrenamiento (6,909 con desarrollo, 1,632 solo con validación). No es fuga (test no intervino en ninguna decisión);
  infla algo la cifra oficial. Al quitar también las aproximadas la prevalencia baja de 55.1 % a 46.7 %, y hasta el
  baseline pasa de F1 macro 0.3551 a 0.3181: parte de esa caída es composición, no memoria. Parada temprana del MLP:
  47.4 % de su validación interna con gemelo exacto (simulación); no afecta al campeón.
- Todos los modelos pierden especificidad al pasar de validación a prueba (FPR entre 26 % y 39 %,
  sin contar Naive Bayes): las particiones oficiales no tienen el mismo tráfico normal.
- Mejor AP en prueba: Random Forest, 0.9883. No se cambia el campeón.
- Multiclase (Random Forest): F1 macro 0.5350 en prueba; Analysis, Backdoor y DoS casi no se
  distinguen entre sí.

## Advertencias y límites de esta ejecución

- **k-NN: 2 de 4 configuraciones** y **Gradient Boosting: 7 de 8**, truncadas por presupuesto. La
  estimación del piloto para k-NN se quedó corta: las dos configuraciones tardaron 15 min 55 s y
  14 min 50 s, y el presupuesto de 30 min se agotó.
- **Corrección del tiempo de k-NN.** Este archivo decía «k-NN 38 min». Los logs
  (`results/tune_final_console.log`, líneas de las 21:07:41 a las 21:38:26, y los 1,845.9 s de
  `search_binary_final_status.json`) dan **30 min 46 s**. El resultado de k-NN no cambia.
- **Ejecución accidental del 16 de noviembre, 20:42–20:46.** Se relanzaron `tune`, `freeze` y
  `evaluate` sobre `final` y se interrumpieron. `freeze` y `evaluate` no escribieron nada. `tune`
  añadió una fila de k-NN a `results/search_binary_final.csv` (130 filas en vez de 129) y puso a
  cero los contadores de dummy, logística, SGD y SVM lineal en `search_binary_final_status.json`.
  Campeón, umbral, `artifacts/final/` y métricas no cambiaron (verificado: ver «Integridad»). La
  fila se conserva; es posterior al experimento original y queda fuera de sus tablas **por su
  fecha, no por su AP**. El experimento original de k-NN son 2 configuraciones; así lo cuentan la
  tabla 3 y el anexo D del reporte, que declara la fila añadida (D32). Desde esta revisión esas etapas se rechazan sobre una ejecución congelada (D29).
- La variante «pesos de clase» de LightGBM se añadió a la ablación después de la evaluación en
  prueba (D26); no afecta al campeón ni al umbral.
- El cuerpo del reporte ocupa 10 páginas, dentro de lo sugerido (D34).
- Ningún ajuste final emitió avisos de convergencia.
- La trazabilidad por contexto (D30) y el registro de `validation_fraction` (D31) aplican solo a
  ejecuciones nuevas. Los resultados del 15 de noviembre no la tienen y no se les atribuye.
- La app emite avisos de Streamlit por `use_container_width` (parámetro en retirada). Funciona con
  la versión fijada, 1.67.0; habría que cambiarlo antes de subir de versión.
- Portada completa (integrantes, curso, profesora). La fecha de entrega es opcional: si se añade en
  `configs/default.yaml`, repetir `python proyecto_final.py --stage report`. `docs/CONTRIBUTIONS.md`
  registra el trabajo como conjunto.

## Tiempos medidos

| Etapa | Tiempo |
|---|---|
| `benchmark --profile benchmark` | 7 min 16 s |
| `tune --profile final` | 2 h 6 min (k-NN 30 min 46 s, Gradient Boosting 20 min) |
| `freeze` | 13 min |
| `evaluate` | 15 min (14 de ellos, k-NN) |
| `sensitivity` | 5 s |
| `report` | 5 s |

Revisión rápida, medida el 16 de noviembre de 2026 en una copia limpia del ZIP (entorno nuevo con
`requirements.txt`):

| Paso | Tiempo |
|---|---|
| `pip install -r requirements.txt` | 17 s (depende de la red y de la caché de pip) |
| `--stage demo` (sin `data/raw`) | 1.5 s de proceso; 0.026 s para predecir 1,000 registros |
| App: 6 páginas con `AppTest` (sin `data/raw`) | 2.9 s |
| App: `streamlit run` hasta responder | 1 s |
| `--stage quick` (solo con el CSV de entrenamiento) | 9.0 s de proceso; 7.3 s de búsqueda |
| `python -m pytest tests -q` (proyecto, 42 pruebas) | 5 s |

Resultados de esas ejecuciones (no sustituyen a los de la tabla anterior):

- `demo`, muestra de 1,000 registros: accuracy 0.8540, F1 macro 0.8490, recall de ataque 0.9904,
  FPR 0.2956, ROC-AUC 0.9791, AP 0.9829 (TP 518, TN 336, FP 141, FN 5).
- `quick`, CV de 2 folds sobre 5,000 filas de desarrollo: HistGradientBoosting AP 0.9928,
  regresión logística 0.9922, árbol de decisión 0.9834, Dummy 0.6806.

## Integridad tras la ejecución accidental

`python scripts/verify_artifacts.py` (solo lectura; no regenera ningún hash):

- **19 de 19 hashes coinciden con `artifacts/final/frozen.json`:** el campeón, los 15 modelos
  binarios y los 3 multiclase. No hay archivos de modelo sin registrar.
- **`frozen.json` no cambió:** su SHA-256 (`d9b06c76…`) es el que anotó la evaluación en
  `results/evaluation_log.json` el 15 de noviembre a las 23:34, antes del incidente. Las fechas
  de modificación de los 19 artefactos y de `frozen.json` son del 15 de noviembre, 23:06–23:19.
- **Los modelos se comportan igual:** cada modelo binario vuelve a puntuar 3,250 registros de
  demo y reproduce los scores guardados por la evaluación original (diferencia máxima 0 en 12
  modelos y menor que 1e-13 en los tres lineales).
- **Hallazgo sobre k-NN (D36):** su score depende del tamaño del lote cuando hay vecinos
  empatados en distancia. En un lote pequeño, 15 de 3,250 registros difieren (hasta 0.032, sin
  cambiar ninguna decisión); en un lote grande, como el de la evaluación, coincide exactamente.
  No es un cambio del archivo, cuyo hash coincide.
- **No hay respaldo anterior al incidente.** La única copia previa era
  `entrega/sentinel_entrega.zip` del 15 de noviembre, y se sobrescribió al reempaquetar durante
  esta revisión, antes de plantear esta comprobación. Contenía el campeón y `frozen.json`, no los
  demás modelos. Sin Time Machine ni otras copias en el equipo. La verificación se apoya, por
  tanto, en el hash anotado antes del incidente y en la reproducción de scores, no en una
  comparación con un respaldo.

## Verificaciones de la revisión

- Copia limpia sin `data/raw`: `demo` y la app funcionan; con solo el CSV de entrenamiento,
  `quick` funciona. Tras cada paso, los SHA-256 de `artifacts/`, `results/`, `data/demo/` y
  `reports/` de la copia son idénticos a los de antes.
- En el proyecto: `artifacts/final/` (campeón, `frozen.json` y los 18 modelos), `splits.npz`, datos
  de demo y todas las tablas y métricas de `results/` conservan su SHA-256 de antes de la revisión.
  Cambiaron, a propósito, el reporte (`.md` y `.pdf`) y sus figuras `res_*.png` regeneradas.
- **Dependencias completas, en un entorno separado** (copia limpia del ZIP con un `.venv` nuevo;
  el `.venv` del proyecto no se tocó: su `pip freeze` es idéntico antes y después).
  `pip install -r requirements-dev.txt` instaló las 13 versiones fijadas en 20 s y `pip check` no
  encontró conflictos. Se importaron todos los paquetes y módulos del proyecto, con XGBoost y
  LightGBM en el registro (16 modelos). `--stage report` generó ahí el reporte en 5 s: el `.md`
  es idéntico byte a byte al del proyecto y el PDF tiene las mismas 15 páginas. `pytest` en esa
  copia: 40 pasan y 2 se omiten (necesitan el CSV de entrenamiento). Los modelos de XGBoost y
  LightGBM cargaron y reprodujeron sus scores guardados.
- **No verificado en ese entorno:** `tune`, `freeze` y `evaluate` (no se ejecutaron, a propósito),
  ni la instalación en Windows, Linux u otra versión de Python. Una reproducción íntegra desde
  cero tampoco se ha ejecutado en esta revisión.
- `--stage report` con solo `requirements.txt` termina con un mensaje que pide
  `requirements-full.txt`; `--stage freeze` y `--stage tune --profile final` se rechazan.

## Comandos ejecutados

```bash
python proyecto_final.py --stage audit
python proyecto_final.py --stage eda
python proyecto_final.py --stage benchmark --profile smoke
python proyecto_final.py --stage tune --profile smoke
python proyecto_final.py --stage freeze --profile smoke
python proyecto_final.py --stage benchmark --profile pilot
python proyecto_final.py --stage benchmark --profile benchmark
python proyecto_final.py --stage tune --profile final
python proyecto_final.py --stage freeze --profile final
python proyecto_final.py --stage evaluate
python proyecto_final.py --stage report
python -m pytest tests -q
python scripts/package_submission.py
```

Revisión del 16 de noviembre de 2026:

```bash
python proyecto_final.py --stage demo
python proyecto_final.py --stage quick
python proyecto_final.py --stage report            # reporte de 10 páginas de cuerpo
python -m pytest tests -q
python scripts/verify_artifacts.py                 # integridad: hashes y scores
python scripts/package_submission.py --sin-datos   # usado para las pruebas en copia limpia
python scripts/package_submission.py
```

Revisión del 17 de noviembre de 2026 (D38; sin reentrenar ni volver a evaluar):

```bash
python proyecto_final.py --stage sensitivity       # 5 s; lee predicciones históricas y umbrales congelados
python proyecto_final.py --stage report            # 16 páginas: 10 de cuerpo, 6 de anexos
python -m pytest tests -q                          # 53 pasan
python scripts/verify_artifacts.py                 # sin discrepancias
python scripts/package_submission.py
python scripts/package_submission.py --sin-datos
```

Verificado en esa revisión:

- Los 74 archivos previos de `artifacts/`, `data/` y `results/` conservan su SHA-256; solo se añadieron
  `results/sensibilidad_coincidencias.csv` y `.json`.
- La tabla reproduce `results/metrics_final.csv` (oficial y sin exactas) con diferencia < 1e-12 en los 15 modelos.
- Copia limpia de `sentinel_entrega_sin_datos.zip` con un `.venv` nuevo: `--stage demo` funciona sin
  `data/raw`; la app responde con `streamlit run`; con `requirements-dev.txt`, `pip check` sin conflictos,
  `pytest` 50 pasan y 3 se omiten (necesitan `data/raw`), y `--stage report` produce un `.md` idéntico
  byte a byte al del proyecto leyendo la tabla guardada. `--stage sensitivity` sin `data/raw` termina con
  un error que indica qué archivo descargar.
- PDF inspeccionado página a página: tablas 7, F1 y F2 legibles; la figura de importancias pasó al anexo E (E5).

Revisión del 30 de noviembre de 2026 (auditoría contra «Proyecto Final - Aprendizaje Automático»; sin reentrenar ni
volver a evaluar):

```bash
python proyecto_final.py --stage demo              # sin cambios: mismas métricas de la muestra de demo
python proyecto_final.py --stage report            # 21 páginas: portada, 10 de cuerpo, 10 de anexos
python -m pytest tests -q                          # 52 pasan, 3 se omiten (sin data/raw en esta copia)
python scripts/verify_artifacts.py                 # sin discrepancias en lo presente
```

Cambios:

- Presentación oral nueva en `presentacion/` (la consigna la exige como tercer entregable).
- Reporte: portada en página propia; anexo G (diccionario de los 42 predictores y de las 3 columnas excluidas);
  anexo H (todas las métricas de resustitución y validación de los 15 modelos, como la tabla 4 para prueba);
  figuras E6–E8 (correlación de Spearman, asociación con la etiqueta, ceros y faltantes), que se generaban en `eda`
  pero no aparecían; «Dra.» en la portada. El cuerpo sigue en 10 páginas sin contar la portada.
- `--stage report` ya no exige `results/predictions_*.csv.gz` (no versionados): sin ellos reutiliza las figuras
  `res_*.png` guardadas. En esta copia el `.md` salió idéntico byte a byte al anterior antes de añadir contenido.
- `scripts/package_submission.py` exige la presentación y deja fuera el PDF de la consigna.
- Versión anterior del reporte en `reports/historico/reporte_tecnico_2026-11-17.*`.

## Bloqueos

Ninguno.
