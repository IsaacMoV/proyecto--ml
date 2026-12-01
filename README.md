# Sentinel — detección de intrusiones con UNSW-NB15

Proyecto final de Aprendizaje de Máquina. Clasificación supervisada de flujos de red (normal frente a
ataque) con una comparación amplia de algoritmos bajo un protocolo común, y una aplicación web de
demostración que ejecuta inferencia real con el modelo congelado.

> Benchmark de laboratorio publicado en 2015. No demuestra protección de redes actuales ni detección
> de ataques desconocidos. La app reproduce registros del dataset; no captura tráfico real.

**Pregunta de investigación.** ¿Cómo influyen la familia de clasificador, el tratamiento del
desbalance y el umbral de decisión en la detección de ataques y la tasa de falsas alarmas en
UNSW-NB15? ¿Qué características contribuyen más y qué familias de ataque son más difíciles de
detectar?

El proyecto ya está entrenado y evaluado. El modelo final, sus resultados y el reporte vienen
incluidos: **para revisarlo no hace falta reentrenar nada.**

## 1. Instalación

Probado con Python 3.12.4 (macOS arm64).

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt           # revisión rápida y aplicación
```

Para reproducir los experimentos o ejecutar las pruebas, instala en el mismo entorno (cada archivo
incluye al anterior, así que basta con uno):

```bash
pip install -r requirements-full.txt      # todas las etapas y todos los modelos
pip install -r requirements-dev.txt       # lo anterior + pytest
```

| Archivo | Qué instala | Para qué |
|---|---|---|
| `requirements.txt` | NumPy, pandas, scikit-learn, joblib, PyYAML, Streamlit, Altair | `--stage demo`, `--stage quick` y la app |
| `requirements-full.txt` | lo anterior + imbalanced-learn, matplotlib, fpdf2, XGBoost, LightGBM | Reproducir todos los modelos, las ablaciones y el reporte |
| `requirements-dev.txt` | lo anterior + pytest | Ejecutar las pruebas |

## 2. Revisión rápida

Dos comandos que terminan en segundos. Escriben solo en `revision/` y **no modifican** el modelo
final, sus resultados ni el reporte.

```bash
python proyecto_final.py --stage demo     # no necesita data/raw
python proyecto_final.py --stage quick    # necesita data/raw/UNSW_NB15_training-set.csv
```

| Etapa | Qué hace | Salidas | Tiempo medido* |
|---|---|---|---|
| `demo` | Carga el campeón congelado, verifica su SHA-256 y predice sobre 1,000 registros reales de `data/demo/demo_records.csv`. Muestra tiempo, métricas y ejemplos de aciertos y errores. No ajusta nada | `revision/demo/` | 1.5 s (0.03 s de predicción) |
| `quick` | Compara regresión logística, árbol de decisión e HistGradientBoosting (más el baseline Dummy) sobre una muestra común de 5,000 filas de entrenamiento: 2 folds comunes agrupados por duplicados, 2 configuraciones por modelo, preprocesamiento dentro del pipeline. No usa el test oficial | `revision/quick/` | 9 s |

\* Apple M1, 8 GB, en una copia limpia del ZIP. En otro equipo el tiempo será distinto; cada
ejecución registra el suyo en `resumen.json`.

Cómo leer las salidas:

- Las métricas de `demo` son de **esa muestra de 1,000 registros**, no del test completo. Las del
  test completo (82,332 registros) están en `results/metrics_final.csv` y en el reporte.
- Las cifras de `quick` son validación cruzada sobre 5,000 filas. No son comparables con la tabla
  final (140,273 filas, 5 folds) ni sustituyen la evaluación en test.
- `quick` sin el baseline: `--models logreg,tree,hgb`. k-NN no forma parte de la ruta rápida.

## 3. Aplicación

```bash
python -m streamlit run app.py
```

Abre en <http://localhost:8501>. Seis páginas: Resumen, Monitor, Analizar CSV, Comparar modelos,
Explicar y Metodología. La app nunca entrena: carga `artifacts/final/champion.joblib` (verificando
su hash), `data/demo/` y las tablas de `results/`. No necesita `data/raw`.

Si falta alguno de esos archivos, la app lo indica y pide **restaurarlo** (desde el ZIP de la
entrega o tu respaldo). Reentrenar es el último recurso y produciría una ejecución distinta de la
entregada.

## 4. Resultados y reporte

- Reporte técnico: [reports/reporte_tecnico.pdf](reports/reporte_tecnico.pdf) (portada, 10 páginas de
  cuerpo y 10 de anexos, con el diccionario de variables y las métricas de entrenamiento de los 15 modelos).
- Presentación oral (10 min): [presentacion/Sentinel_presentacion.pptx](presentacion/Sentinel_presentacion.pptx),
  con reparto por integrante y guion en las notas del presentador. Fuente en `presentacion/fuente/`.
- Estado, cifras y tiempos: [docs/STATUS.md](docs/STATUS.md).
- Campeón: Gradient Boosting, umbral 0.498 elegido en validación. En la prueba oficial: accuracy
  0.8725, F1 macro 0.8663, recall de ataque 0.9873, FPR 0.2682, ROC-AUC 0.9829, AP 0.9872.

## 5. Reproducción completa

Solo si quieres repetir los experimentos. Requiere `pip install -r requirements-full.txt`, los dos
CSV oficiales en `data/raw/` (el ZIP de la entrega ya los incluye; origen y hashes en
[docs/DATA_SOURCE.md](docs/DATA_SOURCE.md)) y unos 2 GB de RAM libres.

Tiempos observados en la ejecución del 15 de noviembre de 2026 (Apple M1, 8 GB):

| Comando | Qué hace | Tiempo observado |
|---|---|---|
| `python proyecto_final.py --stage audit` | Integridad, duplicados, manifiesto | segundos |
| `python proyecto_final.py --stage eda` | Figuras y resumen de entrenamiento | segundos |
| `python proyecto_final.py --stage benchmark --profile smoke` | Prueba de funcionamiento | segundos |
| `python proyecto_final.py --stage benchmark --profile benchmark` | Tabla exploratoria, 30,000 filas | 7 min 16 s |
| `python proyecto_final.py --stage tune --profile final` | Búsqueda final, ablaciones, multiclase | 2 h 6 min (k-NN: 30 min 46 s) |
| `python proyecto_final.py --stage freeze` | Campeón y umbral en validación | 13 min |
| `python proyecto_final.py --stage evaluate` | Evaluación única en test y datos de demo | 15 min (14 de k-NN) |
| `python proyecto_final.py --stage sensitivity` | Test con y sin coincidencias de predictores con train (solo lee; necesita `data/raw`) | 5 s |
| `python proyecto_final.py --stage report` | Figuras, reporte `.md` y `.pdf` (lee la tabla de sensibilidad ya guardada) | 5 s |
| `python -m pytest tests -q` | Pruebas (requiere `requirements-dev.txt`) | 5 s |
| `python scripts/package_submission.py` | ZIP de entrega, con verificación de contenido | segundos |

Son tiempos medidos una vez, no garantías. Las búsquedas se pueden interrumpir con Ctrl-C y
reanudar con el mismo comando. Semilla fija: 42.

**La ejecución final entregada está protegida.** Como `artifacts/final/frozen.json` ya existe,
`benchmark`, `tune` y `freeze` sobre el perfil `final` se niegan a ejecutarse para no sobrescribirla
ni añadirle filas. Para una ejecución nueva usa otro identificador:

```bash
python proyecto_final.py --stage tune   --profile final --run-id rev1
python proyecto_final.py --stage freeze --profile final --run-id rev1
```

Escribe en `artifacts/final-rev1/` y `results/*_final-rev1.*`, con su huella de contexto (hash de
datos, configuración, particiones y código) en `results/search_binary_final-rev1_contexto.json`.
La app sigue usando `artifacts/final/`.

**Sobre el test.** `--stage evaluate` solo evalúa la ejecución final congelada. Repetirlo sobre esa
misma ejecución para reproducir sus cifras es legítimo y no es una fuga: no se decide nada con el
resultado (queda anotado en `results/evaluation_log.json`). Lo que el proyecto impide es otra cosa:
evaluar en test una ejecución con `--run-id`, porque comparar ejecuciones mirando el test sería
elegir con él. Para reproducir todo desde cero, hazlo en una copia aparte del proyecto sin
`artifacts/final/` ni `results/`; ahí las etapas corren como `final` sin tocar la entrega.

Integridad de la ejecución entregada (solo lectura, no entrena):

```bash
python scripts/verify_artifacts.py
```

## Estructura

```text
proyecto_final.py        Punto de entrada (argparse); orquesta las etapas
app.py                   Aplicación Streamlit (6 páginas); nunca entrena
configs/default.yaml     Semilla, perfiles, presupuestos, límites y datos de portada
src/data.py              Carga, esquema de predictores, manifiesto, particiones y folds
src/validation.py        Auditoría de integridad
src/preprocessing.py     Preprocesadores por tipo de modelo; selector para la ablación
src/models.py            Registro de clasificadores y espacios de búsqueda
src/experiments.py       Búsqueda, ablaciones, congelación, evaluación final y etapa quick
src/evaluation.py        Métricas, regla de umbral, bootstrap
src/inference.py         Validación de esquema, predicción (CLI y app) y etapa demo
src/reporting.py         EDA, figuras y reporte
tests/                   Pruebas (con fixtures sintéticos, marcados como tales)
artifacts/               Particiones, pipelines y protocolo congelado
results/                 Tablas y métricas en CSV/JSON de la ejecución final
revision/                Salidas de demo y quick (se regeneran; no se versionan)
reports/                 Reporte técnico (.md, .pdf), figuras e histórico
presentacion/            Diapositivas de la exposición oral (.pptx) y su generador
docs/                    Fuente de datos, decisiones, protocolo, despliegue, guion y defensa
data/demo/               Registros de test reservados para la app y la etapa demo
```

## Pendiente de completar por el equipo

- Fecha de entrega (opcional): cuando la tengan, escríbanla en `fecha_de_entrega` del bloque `portada`
  de `configs/default.yaml` y ejecuten `python proyecto_final.py --stage report`. Mientras quede en
  `null`, la portada simplemente no muestra esa fila.
- Subida a GitHub y despliegue: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).
- ZIP de entrega: los CSV de `data/raw/` no se versionan en Git. Antes de `python scripts/package_submission.py`
  hay que colocarlos ahí (origen y SHA-256 en [docs/DATA_SOURCE.md](docs/DATA_SOURCE.md)); sin ellos el script
  avisa y la verificación falla. Conviene copiar también `results/predictions_*.csv.gz` desde el equipo donde se
  evaluó: sin ellos `--stage report` funciona, pero reutiliza las figuras `res_*.png` en vez de redibujarlas.

## Documentación

- [Protocolo experimental](docs/EXPERIMENT_PROTOCOL.md) · [Decisiones](docs/DECISIONS.md)
- [Estado y resultados reales](docs/STATUS.md)
- [Guion de demo](docs/DEMO_SCRIPT.md) · [Preguntas de defensa](docs/DEFENSA_ORAL.md)
- [Publicación manual](docs/DEPLOYMENT.md) · [Contribuciones](docs/CONTRIBUTIONS.md)

## Datos y cita

UNSW-NB15: Moustafa, N., y Slay, J. (2015). *UNSW-NB15: a comprehensive data set for network
intrusion detection systems*. MilCIS, IEEE. Uso académico libre según la fuente oficial:
<https://research.unsw.edu.au/projects/unsw-nb15-dataset>.
