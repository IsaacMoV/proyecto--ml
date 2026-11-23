# Protocolo experimental

Fijado antes de mirar cualquier resultado sobre el CSV de test. Lo implementan `src/data.py`
(particiones) y `src/experiments.py` (búsqueda, congelación y evaluación).

## 1. Conjuntos

| Conjunto | Origen | Uso |
|---|---|---|
| Desarrollo (80 %) | CSV training | Validación cruzada, búsqueda de hiperparámetros, ablaciones, ajuste final |
| Validación de decisión (20 %) | CSV training | Elegir campeón y umbral |
| Test | CSV testing completo | Una evaluación final de lo congelado |

- La división 80/20 es estratificada por familia de ataque y **agrupada por hash de predictores**:
  filas con predictores idénticos quedan siempre del mismo lado.
- Los folds de validación cruzada siguen el mismo criterio (`StratifiedGroupKFold`, semilla 42) y
  son **los mismos para todos los modelos** de un perfil. Se guardan en `artifacts/`.
- Ningún modelo se entrena con filas de test, tampoco después de evaluar.

## 2. Perfiles de ejecución

| Perfil | Filas de desarrollo | Folds | Configuraciones por modelo | Para qué |
|---|---|---|---|---|
| `quick` | 5,000 (muestra fija) | 2 | 2 | Revisión rápida (`--stage quick`): logística, árbol, HistGB y Dummy. Escribe en `revision/quick`. No toca test |
| `smoke` | 4,000 | 2 | 2 | Verificar que todo corre. No toca test |
| `pilot` | 30,000 | 3 | 1 | Medir coste antes del benchmark |
| `benchmark` | 30,000 (muestra fija) | 3 | 8 | Tabla exploratoria, incluye SVC RBF |
| `final` | todas (~140,000) | 5 | 12 (8 en ensambles costosos, 4 en k-NN) | Resultado que se congela |

Las tablas de `quick`, `benchmark` y `final` no se mezclan: usan tamaños de entrenamiento distintos.

**Protección y trazabilidad (desde el 16 de noviembre de 2026).** Un perfil con `frozen.json` no
admite más búsquedas ni otra congelación; las ejecuciones nuevas usan `--run-id` y no se evalúan en
test. Cada fila nueva de búsqueda lleva una huella de contexto (datos, configuración, particiones y
código); las tablas del 15 de noviembre no la llevan y no se les atribuye. Ver D29 a D31 en
`docs/DECISIONS.md`.

## 3. Búsqueda y selección

1. Para cada modelo se muestrean configuraciones al azar de su espacio (semilla 42) y se validan con
   los folds comunes. **Métrica de selección: Average Precision (AP)**; se registran además
   ROC-AUC, F1 macro, recall de ataque y especificidad.
2. Cada configuración se guarda al terminar (`results/search_binary_<perfil>.csv`). Si se
   interrumpe, el mismo comando reanuda. El presupuesto por modelo es un límite blando que se
   comprueba entre configuraciones; lo no evaluado queda registrado en
   `results/search_binary_<perfil>_status.json`.
3. Las medias de validación cruzada sirven para elegir hiperparámetros. **No son estimaciones
   insesgadas del desempeño**: son el máximo de varias configuraciones evaluadas con los mismos
   datos. La desviación entre folds tampoco es un intervalo de confianza.

## 4. Congelación (`--stage freeze`)

1. La mejor configuración de cada modelo se entrena con todo el desarrollo.
2. Se puntúa la validación de decisión. Para cada modelo se calcula el umbral con la regla fija:
   **máximo F1 de ataque; desempate por menor FPR y luego mayor umbral**.
3. **Campeón:** entre los modelos del núcleo (scikit-learn), el de mayor AP en validación. Si
   varios quedan a ≤ 0.001 de AP, se prefiere el más simple, luego el más rápido al predecir y
   luego el más pequeño.
4. Se guardan los pipelines, sus hashes, umbrales, versiones, configuración y reglas en
   `artifacts/final/frozen.json`.

Tras este paso no se cambia ningún hiperparámetro, umbral ni lista de modelos.

## 5. Evaluación final (`--stage evaluate`)

- Verifica el hash de cada pipeline contra `frozen.json` y evalúa en test, sin ajustar nada.
- Reporta, por modelo: entrenamiento (resustitución), validación y test, con el umbral estándar
  (0.5 para probabilidades, 0 para scores de decisión) y con el umbral de validación.
- Añade: evaluación de sensibilidad en test sin las filas que coinciden con train, recall por
  familia de ataque, bootstrap pareado del campeón frente al segundo y evaluación multiclase.
- Cada ejecución queda registrada en `results/evaluation_log.json`. Repetirla reproduce el mismo
  resultado; no está permitido usarla para volver a elegir. Si se recongela después de evaluar,
  `frozen.json` lo deja marcado y el test deja de ser un holdout independiente.

### 5.1 Sensibilidad a coincidencias de predictores (`--stage sensitivity`)

Análisis descriptivo posterior a la evaluación; no carga, ajusta ni selecciona modelos. Lee
`results/predictions_test.csv.gz` (predicciones históricas), los umbrales de validación de
`frozen.json` y los dos CSV oficiales, y escribe `results/sensibilidad_coincidencias.csv` y `.json`.
`--stage report` lee esa tabla ya guardada (no necesita `data/raw`).

- **Coincidencia exacta:** los 42 predictores idénticos a los de alguna fila del CSV de
  entrenamiento (desarrollo + validación). Se desglosa cuántas coinciden con desarrollo.
- **Coincidencia aproximada (exploratoria):** las 39 numéricas redondeadas a una cifra significativa
  (mitad al par) y `proto`, `service`, `state` exactas. Puede agrupar flujos distintos.
- **Cortes:** oficial, sin exactas, sin exactas ni aproximadas, solo exactas y solo aproximadas
  (sin las exactas). Por corte y modelo: filas, ataques, normales, prevalencia, AP, F1 macro, recall
  de ataque, FPR y la matriz de confusión, con el umbral congelado.
- **Comprobaciones antes de escribir:** cada predicción se une a su fila por `id` (sin `id`
  repetidos ni ajenos, y con la misma etiqueta); los cortes suman el oficial en filas y ataques;
  las exactas recalculadas son las que registró `evaluate`; oficial y «sin exactas» reproducen
  `metrics_final.csv` con diferencia < 1e-12. Si algo falla, no se escribe nada.
- Simula además la partición interna de parada temprana del MLP sobre desarrollo (5 semillas).

## 6. Experimentos complementarios (en desarrollo, mismos folds)

- **Desbalance**, sobre los dos mejores modelos: sin corrección, pesos de clase y
  `RandomOverSampler` dentro de un `Pipeline` de imbalanced-learn (solo remuestrea el entrenamiento
  de cada fold).
- **Selección de variables**, sobre el mejor modelo: 42 variables frente a las 20 mejores según un
  ExtraTrees ajustado dentro de cada fold.
- **Importancia por permutación** del campeón, medida en validación, por variable original.
- **Multiclase**: `attack_cat` como objetivo (10 clases), tres modelos, selección por F1 macro.

## 7. Reproducibilidad

Semilla 42 en Python, NumPy y todos los estimadores que la admiten. Se guardan versiones, sistema,
índices y hashes. Una semilla no garantiza igualdad bit a bit entre plataformas o versiones de
bibliotecas: las diferencias esperables están en los últimos decimales.
