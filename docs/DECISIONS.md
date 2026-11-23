# Decisiones del proyecto Sentinel

Registro de decisiones metodológicas y técnicas, con su motivo. Las decisiones D1–D12 se fijaron
**antes** de ver cualquier resultado sobre el CSV de test.

## Plan por fases

| Fase | Contenido | Comando |
|---|---|---|
| 1 | Auditoría de datos y manifiesto | `--stage audit` |
| 2 | EDA sobre entrenamiento | `--stage eda` |
| 3 | Flujo mínimo verificado (smoke) y app conectada | `--stage benchmark --profile smoke` + `--stage freeze --profile smoke` |
| 4 | Piloto de coste y benchmark exploratorio (muestra de 30,000) | `--profile pilot`, `--profile benchmark` |
| 5 | Búsqueda final, ablaciones y multiclase (desarrollo completo) | `--stage tune --profile final` |
| 6 | Congelación: campeón y umbral en validación | `--stage freeze` |
| 7 | Evaluación única en test, demo, reporte y empaquetado | `--stage evaluate`, `--stage report`, `scripts/package_submission.py` |

## Datos

- **D1. Particiones oficiales, sin invertir.** `UNSW_NB15_training-set.csv` tiene 175,341 filas y
  `UNSW_NB15_testing-set.csv` 82,332, igual que describe la fuente oficial. Se verificó por conteo,
  no por nombre. No se usa la versión completa de 2.5 M de registros.
- **D2. 42 predictores efectivos** (39 numéricos, 3 categóricos), calculados del archivo. Se excluyen
  `id` (ordenado por clase: AUC 0.95 como «predictor» en train), `label` y `attack_cat`.
- **D3. `service == "-"` es una categoría**, no un faltante: el diccionario la define como «servicio
  poco usado». No hay valores faltantes ni infinitos en ninguna partición.
- **D4. No se eliminan valores extremos.** En tráfico de red los extremos pueden ser el ataque. Se
  cuantifican en la EDA; para modelos sensibles a escala se aplica `log(1+x)` y estandarización.
- **D5. Anomalías reportadas, no corregidas:** `is_ftp_login` toma valores 2 y 4 pese a describirse
  como binaria; 229 grupos de predictores idénticos tienen etiquetas en conflicto en train. Se dejan
  como están: corregirlas exigiría información que no tenemos.
- **D6. Duplicados.** 74,301 filas de train repiten predictores. Se agrupan por hash de predictores y
  todas las particiones internas (validación y folds) son estratificadas **por grupo**, de modo que
  un duplicado nunca queda a ambos lados.
- **D7. Coincidencias train–test.** 8,541 filas de test (10.4 %) tienen predictores presentes en
  train. El test oficial se evalúa intacto (resultado principal) y además se reporta una evaluación
  de sensibilidad sin esas filas.

## Protocolo

- **D8. Desarrollo 80 % / validación de decisión 20 %** dentro del CSV training, estratificado por
  familia de ataque. Semilla 42. Índices guardados en `artifacts/splits.npz`.
- **D9. Métrica de selección: Average Precision (AP)** en validación cruzada. F1 macro, ROC-AUC,
  recall de ataque y especificidad se registran como complemento.
- **D10. Umbral:** máximo F1 de ataque en validación; desempate por menor FPR y luego mayor umbral.
  Es una regla académica predefinida, no el coste real de una organización.
- **D11. Campeón:** entre los modelos del núcleo, mayor AP en validación. Si la diferencia es
  ≤ 0.001 (empate práctico) se prefiere el más simple (lineal, Naive Bayes o árbol antes que
  ensambles, redes o vecinos), luego el de menor latencia y luego el de menor tamaño.
- **D12. Las extensiones (XGBoost, LightGBM, SVC RBF) se reportan pero no compiten por el
  despliegue.** Motivo: mantener la app con dependencias mínimas (solo scikit-learn). SVC RBF solo
  entra en la tabla exploratoria sobre muestra común por su coste cuadrático.
- **D13. Sin refit tras elegir el umbral.** El modelo evaluado en test es el entrenado en desarrollo;
  reentrenar con validación cambiaría el modelo y dejaría el umbral sin respaldo.
- **D14. El desbalance está invertido.** En train el 68 % son ataques; la clase minoritaria es
  «normal». El experimento de desbalance (sin corrección, pesos de clase, RandomOverSampler) se
  mantiene porque responde a la pregunta de investigación. No se usa SMOTE sobre one-hot, y SMOTENC
  se omitió: RandomOverSampler basta para el contraste y no crea registros artificiales.

## Implementación

- **D15. Tres preprocesadores según el modelo:** `scaled` (imputación, log1p, estandarización,
  one-hot) para lineales, k-NN, SVM, MLP y Naive Bayes; `onehot` (sin escalar) para árboles y
  ensambles; `native` (categorías nativas) para HistGradientBoosting. Mismos datos y folds para todos.
- **D16. One-hot con `min_frequency=20`:** `proto` tiene 133 categorías, muchas con muy pocos
  registros; las raras se agrupan en «infrecuente» dentro de cada fold. Las categorías no vistas se
  toleran.
- **D17. Búsqueda aleatoria propia, configuración por configuración**, guardando cada resultado al
  terminar. Permite interrumpir y reanudar; el presupuesto por modelo es un límite blando que se
  comprueba entre configuraciones.
- **D18. Paralelismo en un solo nivel:** 4 procesos por folds; cada estimador usa `n_jobs=1`.
- **D19. Scores sin calibrar.** Para modelos con `predict_proba` se usa esa probabilidad estimada tal
  cual; para SVM, `decision_function`, que se nombra «score», no probabilidad.
- **D20. Explicación local por sustitución** (una variable a la vez contra su valor típico en tráfico
  normal). Se prefirió a SHAP para no añadir dependencias; se rotula como aproximación no causal.
- **D21. PDF con fpdf2** y la fuente DejaVu que ya incluye matplotlib: sin LaTeX ni pandoc.
- **D22. Datos de demo tomados de test**, solo de filas sin coincidencia con train, generados después
  de la evaluación final para no mirar test antes de congelar.
- **D23. Entorno:** Python 3.12 en `.venv` local; versiones fijadas en `requirements.txt` son las
  realmente instaladas y probadas.

## Ejecución final (15 de noviembre de 2026)

- **D24. Búsquedas truncadas por presupuesto:** k-NN evaluó 2 de 4 configuraciones (30 min 46 s según
  `results/tune_final_console.log`: 15 min 55 s y 14 min 50 s; una versión anterior de esta nota
  decía 38 min, cifra que los logs no respaldan; la
  distancia Manhattan sobre 112 mil filas y la presión de memoria con 8 GB lo hicieron mucho más
  lento que en el piloto) y Gradient Boosting 7 de 8. Se dejan así y se marcan en la tabla 3 del
  reporte; no se inventan puntuaciones para las configuraciones no evaluadas.
- **D25. Campeón por la regla de empate, no por la mejor cifra.** Cuatro modelos del núcleo quedan
  a 0.001 o menos de AP en validación (HistGB, Random Forest, Extra Trees, Gradient Boosting). La
  regla fijada de antemano (complejidad, luego latencia, luego tamaño) elige Gradient Boosting.
  Random Forest obtuvo después un AP algo mayor en prueba (0.9883 frente a 0.9872); no se cambia.
- **D26. Pesos de clase en LightGBM añadidos a la ablación de desbalance.** La ablación corre sobre
  los dos mejores modelos de la CV, que resultaron ser LightGBM y XGBoost; el registro no marcaba
  que LightGBM admite `class_weight`, así que la primera ejecución solo comparó «sin corrección» y
  sobremuestreo. Se corrigió el registro y se añadió esa variante con los mismos folds. Se hizo
  después de la evaluación en prueba, pero es un experimento de validación cruzada en desarrollo que
  no interviene en la elección del campeón ni del umbral. XGBoost no expone `class_weight` y se
  queda con dos variantes.
- **D27. El reporte tiene 12 páginas de cuerpo** (la consigna sugiere 6 a 10) más 3 de anexos. Se
  prefirió no encoger tablas ni quitar figuras exigidas; el equipo puede mover a anexos las figuras
  3 y 8 si quiere acortarlo.

## Revisión del 16 de noviembre de 2026 (sin reentrenar; campeón, umbral y resultados intactos)

- **D28. Etapas de revisión rápida.** `--stage demo` (campeón congelado sobre 1,000 registros de
  `data/demo`, sin ningún ajuste) y `--stage quick` (regresión logística, árbol e HistGB más Dummy
  sobre 5,000 filas de desarrollo, 2 folds agrupados, 2 configuraciones). Escriben solo en
  `revision/demo` y `revision/quick`, con su propio `run.log`. `quick` reutiliza la búsqueda del
  proyecto (`run_search`) con otro directorio de salida, así que comparte pipelines, folds por
  grupos y registro de resultados. Sus cifras no son comparables con las finales.
- **D29. Una ejecución congelada es inmutable.** Si existe `artifacts/<perfil>/frozen.json`,
  `benchmark`, `tune` y `freeze` sobre ese perfil se niegan a ejecutarse (excepto `smoke`). No hay
  opción para forzar la sobrescritura: una ejecución nueva usa `--run-id <id>` y escribe en
  `artifacts/<perfil>-<id>/` y `results/*_<perfil>-<id>.*`. Esas ejecuciones no son «final» y
  `evaluate` no las lleva a test (ver D37). Motivo concreto: el 16 de noviembre a las
  20:42 se relanzó `tune --profile final` y, antes de interrumpirse, añadió una fila de k-NN a
  `results/search_binary_final.csv` y reescribió el estado de cuatro modelos en
  `search_binary_final_status.json` (ver D32).
- **D30. Claves de caché con contexto.** Cada fila nueva de búsqueda lleva una huella `contexto`:
  SHA-256 del CSV de entrenamiento, configuración que afecta al resultado (semilla,
  `validation_fraction`, `onehot_min_frequency`, muestra y folds), huella de la muestra y de la
  asignación de folds, SHA-256 de `src/data.py`, `src/preprocessing.py` y `src/models.py`, y versión
  de scikit-learn. El detalle se guarda en `search_<tarea>_<perfil>_contexto.json`. Una tabla solo
  se reanuda si todas sus filas tienen el mismo contexto. **Las tablas anteriores (`final`,
  `benchmark`, `pilot`, `smoke` del 15 de noviembre) no llevan esa huella y no se les atribuye**: se
  conservan como están y no se mezclan con filas nuevas.
- **D31. `splits.npz` no se regenera en silencio.** La comprobación incluye ahora
  `validation_fraction`: las particiones nuevas la registran; en la existente, que no la guardó,
  solo se contrasta el tamaño observado de la validación (20.0 %). Si el CSV, la semilla o la
  fracción no coinciden, se detiene con un error en vez de sobrescribir la partición de la que
  dependen los modelos y umbrales congelados.
- **D32. Fila de k-NN posterior a la congelación.** `results/search_binary_final.csv` tiene 130
  filas: las 129 de la búsqueda del 15 de noviembre y una de k-NN (`n_neighbors=21, p=2,
  weights=distance`, AP 0.9940) añadida el 16 de noviembre, después de congelar y evaluar. No se
  borra. **Se excluye por procedencia temporal, no por su resultado:** su marca de tiempo
  (2026-11-17T02:43:59 UTC, las 20:43 del 16 de noviembre en hora local) es posterior a la
  congelación (2026-11-16T05:16:10 UTC), así que no formó parte de la búsqueda de la que salió lo
  congelado; quedaría fuera igual si su AP fuera mayor. El experimento original de k-NN son dos
  configuraciones. El reporte separa las filas por esa fecha, cuenta 2 para k-NN en la tabla 3 y
  declara la fila posterior en el anexo D; una prueba lo comprueba. La congelación no se repitió. Los tiempos por modelo de la búsqueda
  original siguen en `results/tune_final_console.log`.
- **D33. Dependencias en tres archivos.** `requirements.txt` (demo, quick y app; es el que instala
  Streamlit Community Cloud), `requirements-full.txt` (reproducción de todos los modelos, ablaciones
  y reporte; incluye XGBoost y LightGBM) y `requirements-dev.txt` (pruebas). Una etapa completa
  lanzada sin sus dependencias termina con un mensaje que indica qué instalar.
- **D34. Reporte en 10 páginas de cuerpo** (sustituye a D27). Cuatro figuras secundarias pasaron al
  anexo E (categóricas, curva de umbral, entrenamiento/validación/prueba y detección por familia),
  se redujo el tamaño de las demás y se quitó el salto de página tras el resumen. No se eliminó
  ninguna tabla ni cifra. La versión anterior está en `reports/historico/`. Los datos de portada se
  leen del bloque `portada` de `configs/default.yaml`.
- **D35. Mensajes de la app.** Cuando falta un artefacto, la app pide restaurarlo desde la entrega o
  el respaldo; reentrenar se menciona solo como último recurso.
- **D36. Integridad tras el incidente y sensibilidad de k-NN al tamaño del lote.**
  `scripts/verify_artifacts.py` (solo lectura) comprueba el SHA-256 del campeón, de los 15 modelos
  binarios y de los 3 multiclase contra `frozen.json`; el de `frozen.json` contra el que anotó la
  evaluación del 15 de noviembre en `results/evaluation_log.json`; y vuelve a puntuar 3,250
  registros de demo con cada modelo binario para compararlos con los scores guardados en
  `results/predictions_test.csv.gz`. Todo coincide. Al hacerlo apareció una propiedad de k-NN que
  conviene conocer: puntuando esos registros en un lote pequeño, 15 de 3,250 obtienen un score
  distinto (hasta 0.032; ninguna decisión cambia). No es un cambio del modelo: los 15 tienen
  vecinos empatados en distancia en la frontera del vecino 41, y scikit-learn los desempata de
  forma distinta según el tamaño del lote (por debajo de unas 8,192 consultas paraleliza de otra
  manera). En un lote grande, como el de la evaluación original, los scores se reproducen
  exactamente; el verificador compara en esas condiciones. No afecta al campeón (Gradient
  Boosting) ni a la app. **No existe un respaldo anterior al incidente contra el que comparar:** la
  única copia previa era `entrega/sentinel_entrega.zip` del 15 de noviembre, que se sobrescribió al
  reempaquetar durante esta revisión (contenía el campeón y `frozen.json`, no los demás modelos).
  La evidencia independiente disponible es el hash de `frozen.json` anotado antes del incidente y
  las fechas de modificación de los artefactos (15 de noviembre, 23:06–23:19).
- **D37. Política de `--run-id` y uso del test.** Repetir `--stage evaluate` sobre la ejecución
  final congelada para reproducir sus cifras no es una fuga: nada se elige con ese resultado, y
  cada repetición queda en `results/evaluation_log.json`. Lo que se impide es evaluar en test una
  ejecución con `--run-id`: tener varias ejecuciones evaluadas en test invitaría a quedarse con la
  mejor, y eso sí sería seleccionar con el test. La restricción es una salvaguarda contra el uso
  accidental o selectivo, no una afirmación de que el test «se gasta» al leerlo. Una reproducción
  íntegra desde cero se hace en una copia aparte del proyecto, sin `artifacts/final/` ni
  `results/`; ese camino no se ha ejecutado en esta revisión porque exige repetir el entrenamiento.
- **D38. Coincidencias de predictores train–test: sensibilidad, no corrección** (17 de noviembre de
  2026, aprobado por el usuario). Las filas de test con predictores idénticos a training no son una
  fuga (ninguna decisión usó test), pero hacen que parte del test mida memoria. Se mantiene el test
  oficial intacto como cifra comparable con el benchmark y se añade `--stage sensitivity`, que, con
  las predicciones históricas y el umbral congelado, da el test sin coincidencias exactas (referencia
  prudente) y sin exactas ni aproximadas (exploratorio). **Descartado:** quitar de training las filas
  que aparecen en test (usaría el test para modificar el entrenamiento y obligaría a reentrenar) y
  juntar ambos CSV para volver a partir (rompe el benchmark oficial). El criterio aproximado (39
  numéricas a 1 cifra significativa, 3 categóricas exactas) es el que fijó la auditoría del 16 de
  noviembre antes de calcularlo, sin su unión con el nivel de 2 cifras (cambia 5 filas: 65,195 en vez
  de 65,190 sin coincidencia). Para mantener el cuerpo del reporte en 10 páginas (D34), el detalle
  (criterios, cortes complementarios, todos los modelos, `ct_*` y MLP) va en el anexo F, la figura de
  importancias pasa al anexo E (E5), la tabla 6 muestra los cuatro mejores, el campeón y el baseline,
  y algunas figuras del cuerpo se redujeron ligeramente. La conclusión 1 dice ahora «sin fugas
  detectadas» en vez de «sin fugas». La app aclara que puntúa flujos ya terminados.
