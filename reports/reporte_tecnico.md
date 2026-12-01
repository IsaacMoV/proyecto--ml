<!-- space: 45 -->
# Sentinel: detección de intrusiones en tráfico de red con UNSW-NB15
**Proyecto final de Aprendizaje de Máquina · Clasificación supervisada**

Licenciatura en Ciencia de Datos, UNAM

<!-- space: 30 -->
<!-- widths: 1,3 -->
<!-- align: LL -->
| Campo | Dato |
|---|---|
| Integrantes | Cruz Mendoza Valentina Ayelen; Monroy Villegas Isaac |
| Curso y grupo | Aprendizaje de Máquina |
| Profesora | Dra. Grissel Rodríguez Roldán |

\newpage
## Resumen ejecutivo
Se entrenaron y compararon **14 clasificadores** (más un baseline) para distinguir tráfico normal de ataques en las particiones oficiales de UNSW-NB15 (175,341 registros de entrenamiento y 82,332 de prueba, 42 predictores). Todos se ajustaron con validación cruzada sobre los mismos 5 folds, agrupados para que los registros duplicados no crucen particiones. El modelo y su umbral se eligieron en un conjunto de validación y se congelaron antes de evaluar una sola vez en el conjunto de prueba.

El modelo elegido es **Gradient Boosting**. En prueba obtiene AP = 0.9872, ROC-AUC = 0.9829, F1 macro = 0.8663 y accuracy = 0.8725; detecta el 98.7 % de los ataques con 26.8 % de falsas alarmas sobre el tráfico normal. El baseline que siempre predice la clase mayoritaria tiene accuracy 0.5506 y F1 macro 0.3551.

Tres hallazgos metodológicos condicionan la lectura de los resultados: en entrenamiento los ataques son mayoría (68.1 %), así que la clase difícil es la normal; 74,301 filas de entrenamiento repiten predictores; y 8,541 filas de prueba (10.4 %) coinciden en sus 42 predictores con alguna fila del CSV de entrenamiento. Es un benchmark de laboratorio de 2015: los resultados no demuestran protección de redes actuales.

## 1. Problema y objetivos
Un sistema de detección de intrusiones (IDS) examina el tráfico de red y avisa cuando algo parece un ataque. Sus dos errores cuestan distinto: un ataque no detectado es un riesgo, y una falsa alarma consume tiempo de quien la revisa. Por eso no basta con medir cuántos registros se clasifican bien; hay que ver ambos errores por separado y cómo cambian al mover el umbral de decisión.

**Pregunta principal.** ¿Cómo influyen la familia de clasificador, el tratamiento del desbalance y el umbral de decisión en la detección de ataques y la tasa de falsas alarmas en UNSW-NB15?

**Pregunta complementaria.** ¿Qué características contribuyen más a la clasificación y qué familias de ataque son más difíciles de detectar?

El experimento principal es binario (normal = 0, ataque = 1). Como extensión se clasifica la familia de ataque (10 clases). Queda fuera del alcance capturar tráfico real, detectar ataques no representados en los datos o bloquear conexiones.

## 2. Datos
**Fuente.** UNSW-NB15 (Moustafa y Slay, 2015) se generó en el Cyber Range Lab de UNSW Canberra mezclando tráfico normal con ataques sintéticos de nueve familias. La fuente oficial publica una partición de entrenamiento y otra de prueba, de uso académico libre. Se usaron tal cual; sus hashes SHA-256 están en `results/data_manifest.json`.

<!-- widths: 1.4,1,1,1,1.8,1.8 -->
| Partición | Filas | Columnas | Ataque | Filas con predictores repetidos | Grupos con etiqueta en conflicto |
|---|---|---|---|---|---|
| Entrenamiento | 175,341 | 45 | 68.1 % | 74,301 | 229 |
| Prueba | 82,332 | 45 | 55.1 % | 28,386 | 6 |

**Predictores.** Cada registro describe un flujo de red con 42 variables: 39 numéricas (duración, bytes, paquetes, TTL, carga, jitter, ventanas TCP y conteos de conexiones recientes) y 3 categóricas (`proto`, `service`, `state`). El diccionario oficial describe 49 variables de la versión completa; las particiones omiten direcciones IP, puertos y marcas de tiempo. Se excluyen de los predictores `label`, `attack_cat` e `id`: este último está ordenado por clase y por sí solo alcanza un AUC de 0.95 en entrenamiento, así que usarlo sería una fuga. El diccionario de las 42 variables (grupo, tipo y descripción) está en el anexo G.

**Auditoría.** No hay valores faltantes, infinitos ni negativos. El valor `-` de `service` (53.7 % de las filas) es una categoría documentada («servicio poco usado»), no un faltante. `label` y `attack_cat` son consistentes en todas las filas. `is_ftp_login` toma valores 2 y 4 aunque se describe como binaria; se reporta y no se corrige. `state` tiene 2 categorías que solo aparecen en prueba, por lo que la codificación debe tolerar categorías desconocidas.

![Figura 1. Balance de clases y familias en la partición de entrenamiento. Los ataques son mayoría; Worms tiene 130 registros.](figures/eda_balance.png){w=100}
**Duplicados y fugas.** 74,301 filas de entrenamiento tienen predictores idénticos a otra fila (101,040 combinaciones únicas), y en 229 combinaciones conviven etiquetas distintas: esos registros son indistinguibles para cualquier modelo. Si un duplicado cae en entrenamiento y su copia en validación, la validación deja de medir generalización. Por eso todas las particiones internas se hacen por grupos de predictores idénticos. Además, 8,541 filas de prueba tienen **coincidencias de predictores** con el CSV de entrenamiento (42 valores idénticos). No es una fuga, porque ninguna decisión usó la prueba, pero esas filas miden en parte memoria; los CSV no permiten saber si son la misma conexión. La prueba oficial se evalúa intacta y se añade un análisis de sensibilidad (sección 6.5).

**Análisis exploratorio** (solo con datos de entrenamiento). 14 de las 39 variables numéricas tienen asimetría mayor que 10 y, en la variable mediana, el 10.1 % de los valores cae fuera de 1.5 veces el rango intercuartílico. No se eliminaron: en tráfico de red un valor extremo puede ser precisamente el ataque. Para los modelos sensibles a la escala se aplica log(1+x), válida porque todas las variables son no negativas. Hay 14 pares de variables con |ρ| de Spearman ≥ 0.95 (por ejemplo `tcprtt` con `synack` y `ackdat`): la información es redundante, lo que afecta a la interpretación de importancias. Las variables más asociadas con la etiqueta son `sttl` (ρ = 0.732), `ct_state_ttl` (ρ = 0.643), `dload` (ρ = -0.625), `dmean` (ρ = -0.546). La matriz de correlación, la asociación de cada variable con la etiqueta y la proporción de ceros están en las figuras E6 a E8 (anexo E).

![Figura 2. Distribución de log(1+x) por clase para las 12 variables numéricas más asociadas con la etiqueta.](figures/eda_distribuciones.png){w=112}
## 3. Preprocesamiento y control de fugas
Todo el preprocesamiento vive dentro de un `Pipeline` de scikit-learn, de modo que medianas, medias, desviaciones y categorías se aprenden únicamente con las filas de entrenamiento de cada fold. Cada familia de modelos recibe el tratamiento que necesita, sobre los mismos datos y folds:

- **Modelos sensibles a la escala** (regresión logística, SGD, SVM, k-NN, MLP, Naive Bayes): imputación por mediana, log(1+x), estandarización y one-hot de las categóricas.
- **Árboles y ensambles**: imputación y one-hot, sin escalar, porque sus particiones no dependen de la escala.
- **HistGradientBoosting**: categóricas nativas, sin one-hot.

`proto` tiene 133 categorías, muchas con muy pocos registros; las que aparecen menos de 20 veces en el fold se agrupan como «infrecuente», y una categoría nunca vista se trata igual. No se usan códigos ordinales como si fueran distancias. La imputación no tiene efecto en estos datos (no hay faltantes), pero hace que el pipeline tolere archivos incompletos en la aplicación.

Se controlaron tres vías de fuga: **por etiqueta** (se excluyen `label`, `attack_cat` e `id`), **por transformación** (nada se ajusta con datos de validación o prueba) y **por duplicados** (particiones por grupos). El remuestreo del experimento de desbalance se aplica dentro del pipeline, solo al entrenamiento de cada fold. Excepción menor: la parada temprana del MLP (sección 7).

## 4. Modelos y fundamento
Sea x el vector de predictores ya transformado, y ∈ {0, 1} la etiqueta (1 = ataque) y s(x) el score continuo que produce cada modelo; se predice ataque cuando s(x) ≥ t, donde t es el umbral. Se compararon doce clasificadores de scikit-learn, un baseline y dos extensiones (XGBoost y LightGBM).

**Modelos lineales.** La regresión logística modela la probabilidad de ataque con la función sigmoide y minimiza la pérdida logística con penalización L2; C controla cuánto se permite crecer a los pesos:
$$\hat{p}(x)=\sigma(w^{\top}x+b)=\frac{1}{1+e^{-(w^{\top}x+b)}},\qquad \min_{w,b}\ \frac{1}{2}\|w\|^{2}+C\sum_{i}\log\left(1+e^{-\tilde{y}_{i}(w^{\top}x_{i}+b)}\right)$$
con ỹ ∈ {−1, +1}. SGD optimiza la misma pérdida por descenso de gradiente estocástico. La SVM lineal sustituye la pérdida logística por la bisagra al cuadrado, que solo penaliza los puntos dentro del margen o mal clasificados; su salida es una distancia con signo al hiperplano, no una probabilidad:
$$\min_{w,b}\ \frac{1}{2}\|w\|^{2}+C\sum_{i}\max\left(0,\ 1-\tilde{y}_{i}(w^{\top}x_{i}+b)\right)^{2}$$
**Árboles y ensambles.** Un árbol parte el espacio eligiendo en cada nodo la variable y el corte que más reducen la impureza de Gini, G = 1 − Σ pₖ², donde pₖ es la proporción de la clase k en el nodo. Random Forest promedia muchos árboles entrenados con muestras bootstrap y subconjuntos aleatorios de variables, lo que reduce la varianza; Extra Trees además elige los cortes al azar. El boosting construye el modelo de forma aditiva: cada árbol nuevo corrige los errores de los anteriores,
$$F_{m}(x)=F_{m-1}(x)+\eta\,h_{m}(x),\qquad h_{m}\approx-\left.\frac{\partial\,\ell(y,F)}{\partial F}\right|_{F=F_{m-1}}$$
donde η es la tasa de aprendizaje y ℓ la pérdida logística. AdaBoost repondera los registros mal clasificados; Gradient Boosting ajusta cada árbol al gradiente de la pérdida; HistGradientBoosting hace lo mismo agrupando antes cada variable en un máximo de 255 intervalos, lo que lo vuelve mucho más rápido.

**Otros.** k-NN estima la probabilidad como la fracción de ataques entre los k vecinos más cercanos (distancia de Minkowski de orden p). Naive Bayes gaussiano aplica la regla de Bayes suponiendo variables independientes y normales dentro de cada clase. El perceptrón multicapa compone capas h = ReLU(Wx + b) y minimiza la entropía cruzada con penalización α‖W‖².

<!-- widths: 1.5,2.6,2.1 -->
| Modelo | Hiperparámetros explorados | Supuestos y sensibilidad |
|---|---|---|
| Regresión logística, SGD | C o α, penalización, pesos de clase | Frontera lineal; requiere escalar |
| SVM lineal | C, pesos de clase | Frontera lineal; score sin calibrar |
| k-NN | k, ponderación, p | Depende de la escala; inferencia costosa |
| Árbol de decisión | Profundidad, mínimo por hoja, pesos | Alta varianza; no requiere escalar |
| Random Forest, Extra Trees | Árboles, profundidad, variables por corte, mínimo por hoja, pesos | Baja varianza; modelos grandes |
| Naive Bayes gaussiano | Suavizado de varianza | Independencia y normalidad condicionales |
| AdaBoost | Estimadores, tasa de aprendizaje, profundidad base | Sensible a ruido en etiquetas |
| Gradient Boosting, HistGB | Iteraciones, tasa de aprendizaje, tamaño de árbol, regularización | Riesgo de sobreajuste si η es alta |
| MLP | Capas, α, tasa de aprendizaje | Requiere escalar; no convexo |

## 5. Protocolo experimental y métricas
1. **Particiones.** La partición de entrenamiento se dividió en desarrollo (140,273 filas) y validación de decisión (35,068 filas), de forma estratificada por familia y agrupada por predictores idénticos. La partición de prueba se reservó.
2. **Búsqueda.** Para cada modelo se muestrearon configuraciones al azar y se validaron con los mismos 5 folds de desarrollo. Antes, un benchmark exploratorio sobre una muestra fija de 30,000 filas sirvió para medir costes (anexo B).
3. **Selección.** La mejor configuración de cada modelo se entrenó con todo el desarrollo. El campeón es el modelo del núcleo con mayor AP en validación; si varios quedan a 0.001 o menos, se prefiere el más simple, luego el más rápido y luego el más pequeño.
4. **Umbral.** Para cada modelo se eligió en validación el umbral que maximiza el F1 de ataque (desempate: menor FPR). Es una regla académica fija, no el coste real de una organización.
5. **Congelación y prueba.** Pipelines, umbrales y reglas se guardaron con sus hashes y se evaluaron una sola vez en prueba. No se reentrenó después: el modelo evaluado es exactamente aquel para el que se eligió el umbral.

**Métricas.** Con ataque como clase positiva: precisión = TP/(TP+FP), recall = TP/(TP+FN), FPR = FP/(FP+TN) y F1, su media armónica. F1 macro promedia el F1 de ambas clases por igual; F1 ponderado las pondera por su soporte. La accuracy sola engaña: predecir siempre «ataque» acierta el 68.1 % en entrenamiento sin detectar nada útil. ROC-AUC mide la probabilidad de que un ataque reciba mayor score que un registro normal. La métrica de selección es **Average Precision (AP)**, AP = Σ (Rₙ − Rₙ₋₁) Pₙ, que resume la curva precisión-recall sin interpolar; se prefirió a ROC-AUC porque se concentra en la calidad de las alertas. Ambas dependen solo del orden de los scores, no del umbral. Las medias de validación cruzada se usaron para elegir hiperparámetros y por eso son optimistas; la desviación entre folds no es un intervalo de confianza.

## 6. Resultados
### 6.1 Validación cruzada en desarrollo
<!-- widths: 2.2,0.8,1.7,1,1,1.1,1.1,1.1 -->
| Modelo | Config. | AP (media ± desv.) | ROC-AUC | F1 macro | Recall ataque | Espec. | Ajuste (s/fold) |
|---|---|---|---|---|---|---|---|
| LightGBM † | 12 | 0.9969 ± 0.0001 | 0.9935 | 0.9503 | 0.9767 | 0.9158 | 5.3 |
| XGBoost † | 12 | 0.9969 ± 0.0001 | 0.9934 | 0.9506 | 0.9767 | 0.9164 | 17.1 |
| HistGradientBoosting | 8 | 0.9967 ± 0.0001 | 0.9931 | 0.9468 | 0.9602 | 0.9391 | 17.6 |
| Random Forest | 8 | 0.9967 ± 0.0001 | 0.9930 | 0.9453 | 0.9559 | 0.9435 | 67.1 |
| Extra Trees | 8 | 0.9966 ± 0.0002 | 0.9930 | 0.9491 | 0.9765 | 0.9129 | 119.9 |
| **Gradient Boosting** | 7 | 0.9960 ± 0.0001 | 0.9917 | 0.9440 | 0.9774 | 0.8979 | 131.9 |
| MLP | 12 | 0.9955 ± 0.0002 | 0.9905 | 0.9384 | 0.9729 | 0.8923 | 7.7 |
| k-NN | 2 | 0.9952 ± 0.0004 | 0.9909 | 0.9428 | 0.9716 | 0.9062 | 0.9 |
| AdaBoost | 8 | 0.9947 ± 0.0001 | 0.9888 | 0.9318 | 0.9711 | 0.8790 | 136.0 |
| Árbol de decisión | 12 | 0.9933 ± 0.0003 | 0.9885 | 0.9377 | 0.9678 | 0.9004 | 2.5 |
| Regresión logística | 10 | 0.9933 ± 0.0004 | 0.9865 | 0.9237 | 0.9376 | 0.9223 | 23.8 |
| SVM lineal | 8 | 0.9930 ± 0.0003 | 0.9864 | 0.9239 | 0.9385 | 0.9212 | 10.3 |
| SGD (log-loss) | 12 | 0.9926 ± 0.0006 | 0.9853 | 0.9234 | 0.9393 | 0.9181 | 5.1 |
| Naive Bayes gaussiano | 8 | 0.9648 ± 0.0034 | 0.9281 | 0.4695 | 0.2397 | 0.9998 | 1.3 |
| Dummy (baseline) | 2 | 0.6806 ± 0.0000 | 0.5000 | 0.4050 | 1.0000 | 0.0000 | 1.0 |

Tabla 3. Mejor configuración de cada modelo: media y desviación entre los 5 folds de desarrollo (140,273 filas), con el umbral estándar. «Config.» es el número de configuraciones evaluadas en el experimento original (anexo D). † = extensión fuera de scikit-learn. Búsquedas incompletas: k-NN (truncado por presupuesto); Gradient Boosting (truncado por presupuesto).

Salvo Naive Bayes, todos los modelos quedan entre AP = 0.9926 y 0.9969: ordenar ataques por encima de tráfico normal es fácil en este dataset. Las diferencias aparecen en el punto de operación: con el umbral estándar la especificidad va de 0.879 a 0.944. Naive Bayes queda lejos (F1 macro 0.469) porque su supuesto de independencia no se sostiene con variables tan correlacionadas.

### 6.2 Selección del campeón en validación
Entrenadas las mejores configuraciones con todo el desarrollo, el mayor AP en validación entre los modelos del núcleo es 0.9967 (HistGradientBoosting). Quedan en empate práctico (diferencia ≤ 0.001) 4 modelos: HistGradientBoosting (0.9967), Random Forest (0.9967), Extra Trees (0.9965), Gradient Boosting (0.9958). Todos son del mismo nivel de complejidad, así que la regla predefinida elige el más rápido al predecir: **Gradient Boosting** (2.968 ms por 1,000 registros, 0.141 MB). Su umbral, elegido en validación, es 0.498 sobre la probabilidad estimada.

### 6.3 Evaluación final en prueba
<!-- widths: 2.3,0.9,1,1,1,1,1,1,1,1,1 -->
| Modelo | Umbral | Acc. | Prec. | Recall | F1 ataque | F1 macro | F1 pond. | AUC | AP | FPR |
|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM † | 0.505 | 0.8744 | 0.8229 | 0.9837 | 0.8961 | 0.8687 | 0.8715 | 0.9839 | 0.9882 | 0.2594 |
| XGBoost † | 0.509 | 0.8753 | 0.8241 | 0.9833 | 0.8967 | 0.8696 | 0.8724 | 0.9839 | 0.9882 | 0.2571 |
| HistGradientBoosting | 0.327 | 0.8650 | 0.8103 | 0.9855 | 0.8893 | 0.8581 | 0.8613 | 0.9823 | 0.9870 | 0.2827 |
| Random Forest | 0.374 | 0.8738 | 0.8189 | 0.9897 | 0.8962 | 0.8677 | 0.8705 | 0.9846 | 0.9883 | 0.2682 |
| Extra Trees | 0.507 | 0.8661 | 0.8123 | 0.9842 | 0.8901 | 0.8595 | 0.8625 | 0.9797 | 0.9847 | 0.2786 |
| **Gradient Boosting** | 0.498 | 0.8725 | 0.8185 | 0.9873 | 0.8950 | 0.8663 | 0.8692 | 0.9829 | 0.9872 | 0.2682 |
| MLP | 0.472 | 0.8716 | 0.8162 | 0.9896 | 0.8946 | 0.8651 | 0.8681 | 0.9826 | 0.9868 | 0.2731 |
| k-NN | 0.443 | 0.8533 | 0.7990 | 0.9803 | 0.8804 | 0.8454 | 0.8490 | 0.9734 | 0.9757 | 0.3022 |
| AdaBoost | 0.494 | 0.8420 | 0.7857 | 0.9804 | 0.8723 | 0.8326 | 0.8366 | 0.9730 | 0.9803 | 0.3275 |
| Regresión logística | 0.203 | 0.8208 | 0.7579 | 0.9912 | 0.8590 | 0.8066 | 0.8119 | 0.9688 | 0.9767 | 0.3880 |
| SVM lineal | -0.313 | 0.8382 | 0.7805 | 0.9823 | 0.8699 | 0.8280 | 0.8322 | 0.9674 | 0.9751 | 0.3384 |
| Árbol de decisión | 0.446 | 0.8571 | 0.8047 | 0.9776 | 0.8828 | 0.8498 | 0.8532 | 0.9724 | 0.9720 | 0.2906 |
| SGD (log-loss) | 0.286 | 0.8282 | 0.7730 | 0.9742 | 0.8620 | 0.8173 | 0.8218 | 0.9629 | 0.9711 | 0.3505 |
| Naive Bayes gaussiano | 0.000 | 0.7450 | 0.6931 | 0.9638 | 0.8063 | 0.7167 | 0.7258 | 0.8787 | 0.9124 | 0.5229 |
| Dummy (baseline) | 0.681 | 0.5506 | 0.5506 | 1.0000 | 0.7102 | 0.3551 | 0.3910 | 0.5000 | 0.5506 | 1.0000 |

Tabla 4. Partición oficial de prueba (n = 82,332; 55.1 % de ataques), umbral elegido en validación para cada modelo. Acc. = accuracy; Prec. = precisión; AUC = ROC-AUC. Precisión y recall se refieren a la clase ataque. Orden: AP en validación. En negritas, el campeón.

El campeón clasifica bien el 87.2 % de los registros de prueba, con F1 macro 0.8663. Detecta 44,756 de 45,332 ataques y marca como ataque 9,924 de 37,000 registros normales (FPR 26.8 %). El baseline tiene accuracy 0.5506 y F1 macro 0.3551.

La mejor cifra de AP observada en prueba es la de Random Forest (0.9883 frente a 0.9872 del campeón). El campeón no se cambia: elegir con la prueba convertiría esa cifra en una estimación optimista y dejaría al proyecto sin un conjunto independiente.

Un bootstrap pareado de 300 remuestras sobre las predicciones de prueba (sin reentrenar, suponiendo filas independientes) da para la diferencia de AP entre Gradient Boosting y LightGBM un intervalo del 95 % de [-0.0012, -0.0008]. El intervalo excluye el cero, pero la diferencia es de milésimas y el supuesto de independencia es dudoso con tantos registros repetidos; no se declara una superioridad práctica.

![Figura 3. Comparación en prueba con el umbral de validación de cada modelo.](figures/res_comparacion.png){w=130}
![Figura 4. Curvas ROC (eje horizontal logarítmico) y precisión-recall en prueba. La línea discontinua marca la prevalencia.](figures/res_roc_pr.png){w=142}
![Figura 5. Matriz de confusión del campeón en prueba: conteos y proporciones por clase real.](figures/res_confusion.png){w=90}
### 6.4 Efecto del umbral
<!-- widths: 1.2,1.6,1,1,1,1,1,0.9,0.9 -->
| Conjunto | Umbral | Recall | Prec. | FPR | F1 ataque | F1 macro | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Validación | Estándar (0.500) | 0.9768 | 0.9526 | 0.1037 | 0.9645 | 0.9429 | 1161 | 554 |
| Validación | Elegido (0.498) | 0.9773 | 0.9525 | 0.1039 | 0.9647 | 0.9432 | 1164 | 541 |
| Prueba | Estándar (0.500) | 0.9870 | 0.8192 | 0.2669 | 0.8953 | 0.8668 | 9875 | 590 |
| Prueba | Elegido (0.498) | 0.9873 | 0.8185 | 0.2682 | 0.8950 | 0.8663 | 9924 | 576 |

Tabla 5. Gradient Boosting con el umbral estándar y con el elegido en validación. AP y ROC-AUC no cambian con el umbral.

El umbral elegido (0.498) es menor que el estándar: se alerta con menos evidencia. En prueba el recall pasa de 98.7 % a 98.7 % (14 ataques más detectados) y la FPR de 26.7 % a 26.8 % (49 falsas alarmas más). Los dos umbrales casi coinciden, así que aquí la regla apenas cambia el resultado; la figura E2 (anexo E) muestra cuánto cambiaría con umbrales más alejados. Cuál punto de operación conviene depende del coste relativo de cada error, que este proyecto no conoce.

### 6.5 Entrenamiento, validación y prueba
<!-- widths: 2.2,1.2,1,1,1.3,1.1,1,1,1.3 -->
| Modelo | F1 macro: entren. | valid. | prueba | prueba sin coincid. | AP: entren. | valid. | prueba | prueba sin coincid. |
|---|---|---|---|---|---|---|---|---|
| **Gradient Boosting** | 0.9488 | 0.9432 | 0.8663 | 0.8611 | 0.9966 | 0.9958 | 0.9872 | 0.9833 |
| LightGBM † | 0.9778 | 0.9506 | 0.8687 | 0.8642 | 0.9993 | 0.9969 | 0.9882 | 0.9845 |
| XGBoost † | 0.9738 | 0.9493 | 0.8696 | 0.8650 | 0.9990 | 0.9968 | 0.9882 | 0.9845 |
| HistGradientBoosting | 0.9847 | 0.9488 | 0.8581 | 0.8528 | 0.9997 | 0.9967 | 0.9870 | 0.9827 |
| Random Forest | 0.9830 | 0.9471 | 0.8677 | 0.8624 | 0.9996 | 0.9967 | 0.9883 | 0.9846 |
| Dummy (baseline) | 0.4050 | 0.4050 | 0.3551 | 0.3415 | 0.6806 | 0.6806 | 0.5506 | 0.5185 |

Tabla 6. Resustitución (el modelo evaluado sobre sus propios datos de ajuste), validación, prueba y prueba sin coincidencias exactas de predictores con el CSV de entrenamiento, con el umbral de validación. Los cuatro mejores en validación, el campeón y el baseline. Todas las métricas de entrenamiento y validación de los 15 modelos están en el anexo H.

El campeón pasa de F1 macro 0.9488 en resustitución a 0.9432 en validación y 0.8663 en prueba. La caída de validación a prueba no es solo sobreajuste: la mezcla de clases cambia (68.1 % de ataques en entrenamiento frente a 55.1 % en prueba) y la FPR sube de 10.4 % a 26.8 %, lo que indica que el tráfico normal de prueba se parece menos al de entrenamiento. El umbral, óptimo para la mezcla de validación, deja de serlo en prueba.

**Sensibilidad a coincidencias de predictores.** 8,541 filas de prueba coinciden exactamente en los 42 predictores con alguna fila del CSV de entrenamiento (6,909 con desarrollo, con el que se ajustó el campeón; 1,632 solo con validación). Como sensibilidad exploratoria se quitan además las coincidencias aproximadas (criterio en el anexo F).

<!-- widths: 2.7,0.9,0.9,0.9,0.9,0.8,0.9,1,0.8 -->
| Corte de prueba | Filas | Ataques | Normales | % ataque | AP | F1 macro | Recall ataque | FPR |
|---|---|---|---|---|---|---|---|---|
| Prueba oficial | 82,332 | 45,332 | 37,000 | 55.1 % | 0.9872 | 0.8663 | 0.9873 | 0.2682 |
| **Sin coincidencias exactas** | 73,791 | 38,263 | 35,528 | 51.9 % | 0.9833 | 0.8611 | 0.9853 | 0.2655 |
| Sin exactas ni aproximadas (exploratorio) | 65,195 | 30,414 | 34,781 | 46.7 % | 0.9751 | 0.8499 | 0.9824 | 0.2647 |

Tabla 7. Gradient Boosting, umbral congelado de validación (0.498), predicciones de la evaluación única. Cortes complementarios y todos los modelos, en el anexo F.

La prueba oficial es la cifra comparable con el benchmark; la referencia prudente, la prueba sin coincidencias exactas. La caída al quitar también las aproximadas no es solo memoria: más del 80 % de las filas con coincidencia son ataques, así que cambian la prevalencia (55.1 % → 46.7 %) y la composición de los ejemplos. Hasta el baseline, que no aprende nada, pasa de F1 macro 0.3551 a 0.3181. La FPR casi no cambia: las falsas alarmas no vienen de las coincidencias.

### 6.6 Desbalance y selección de variables
<!-- widths: 1.8,1.6,1.6,1,1.1,1.1,1.1 -->
| Modelo | Tratamiento | AP (media ± desv.) | F1 macro | Recall ataque | Espec. | Ajuste (s/fold) |
|---|---|---|---|---|---|---|
| LightGBM | Sin corrección | 0.9969 ± 0.0001 | 0.9503 | 0.9767 | 0.9158 | 5.3 |
| LightGBM | Pesos de clase | 0.9969 ± 0.0001 | 0.9473 | 0.9571 | 0.9463 | 5.1 |
| LightGBM | RandomOverSampler | 0.9969 ± 0.0001 | 0.9476 | 0.9594 | 0.9429 | 7.8 |
| XGBoost | Sin corrección | 0.9969 ± 0.0001 | 0.9506 | 0.9767 | 0.9164 | 16.6 |
| XGBoost | RandomOverSampler | 0.9968 ± 0.0001 | 0.9477 | 0.9583 | 0.9452 | 23.7 |

Tabla 8. Tratamiento del desbalance en los dos mejores modelos de la validación cruzada (mismos folds, umbral estándar).

El tratamiento del desbalance casi no cambia la capacidad de ordenar (la mayor diferencia de AP entre variantes es menor que 0.0001). Lo que cambia es el punto de operación con el umbral estándar: en LightGBM, los pesos de clase llevan la especificidad de 0.916 a 0.946 y el recall de ataque de 0.977 a 0.957. Dar más peso a la clase minoritaria (aquí, la normal) equivale en la práctica a mover el umbral; no aporta información nueva. No se usó SMOTE: interpolar sobre variables one-hot produciría categorías fraccionarias sin sentido.

<!-- widths: 1.3,1.6,1,1.4,1.7,1.1 -->
| Variante | AP (media ± desv.) | F1 macro | Ajuste completo (s) | Predicción (ms por 1,000) | Tamaño (MB) |
|---|---|---|---|---|---|
| 42 variables | 0.9969 ± 0.0001 | 0.9503 | 4.9 | 26.12 | 2.75 |
| 20 variables | 0.9966 ± 0.0001 | 0.9483 | 8.2 | 24.67 | 2.73 |

Tabla 9. Ablación de selección de variables sobre LightGBM. Las 20 variables se eligen dentro de cada fold con las importancias de un Extra Trees; el tamaño es el del pipeline sin comprimir.

Con 20 variables el AP cambia -0.0003 y el F1 macro -0.0020. Menos de la mitad de las variables conserva prácticamente todo el desempeño, coherente con la redundancia vista en la exploración. Se mantiene el modelo completo como campeón porque así lo fijaba el protocolo y el ahorro no es necesario para la aplicación.

### 6.7 Variables relevantes y familias difíciles
La importancia por permutación mide cuánto cae el AP en validación al desordenar una variable. Las más influyentes para el campeón son `sttl` (0.0999), `smean` (0.0042), `dbytes` (0.0028), `sbytes` (0.0025), `ct_srv_dst` (0.0023). 32 de las 42 variables producen una caída menor que 0.0005. Dos advertencias: cuando varias variables llevan la misma información (los pares correlacionados de la sección 2), permutar una sola apenas afecta porque las otras la suplen, así que su importancia aparece repartida; y la importancia describe lo que usa el modelo, no una relación causal con los ataques (figura E5, anexo E).

Por familia, el recall del campeón en prueba va de 91.5 % en Fuzzers (n = 6,062), 97.7 % en Worms (n = 44), 98.1 % en Analysis (n = 677) hasta 100.0 % en Backdoor. El error dominante no está en los ataques sino en el tráfico normal: la especificidad es 73.2 % (figura E4, anexo E).

### 6.8 Extensión multiclase
<!-- widths: 2,1,1.1,1.1,1.1,1.1,1.3 -->
| Modelo | F1 macro CV | F1 macro valid. | F1 macro prueba | F1 pond. prueba | Acc. prueba | AUC OvR macro |
|---|---|---|---|---|---|---|
| **Random Forest** | 0.6269 | 0.6396 | 0.5350 | 0.7789 | 0.7395 | 0.9401 |
| HistGradientBoosting | 0.6150 | 0.6251 | 0.5297 | 0.7611 | 0.7161 | 0.9550 |
| Regresión logística | 0.4443 | 0.4496 | 0.3837 | 0.7350 | 0.7303 | 0.9545 |

Tabla 10. Clasificación directa de `attack_cat` (10 clases, Normal incluida), elegida por F1 macro en validación.

Distinguir la familia es mucho más difícil que detectar el ataque: el mejor modelo llega a F1 macro 0.5350 en prueba, frente a F1 ponderado 0.7789. La diferencia entre ambos la explican las familias pequeñas. Las peores son Analysis (F1 0.015, n = 677), Backdoor (F1 0.094, n = 583), DoS (F1 0.307, n = 4,089). El detalle por clase y la matriz de confusión están en el anexo C.

## 7. Discusión y limitaciones
**Sobre la pregunta principal.** *Familia de clasificador:* los ensambles de árboles y el boosting ordenan algo mejor que los modelos lineales, pero la distancia es de milésimas de AP en validación y de alrededor de una centésima en prueba; casi cualquier modelo razonable separa bien estas clases. *Desbalance:* corregirlo desplaza el equilibrio entre recall y especificidad sin mejorar el ordenamiento. *Umbral:* es la decisión con mayor efecto práctico; cambia el número de falsas alarmas y de ataques perdidos mucho más que cambiar de modelo.

**Validación frente a prueba.** El desempeño en prueba es menor que en validación para todos los modelos, sobre todo en especificidad. Las dos particiones oficiales no tienen la misma mezcla de clases ni, al parecer, el mismo tráfico normal, de modo que un umbral ajustado en una no se traslada bien a la otra. Es la limitación más importante para cualquier uso real: el umbral habría que recalibrarlo con datos del entorno donde se despliegue.

**Limitaciones.**
- Los datos son de 2015 y los ataques, sintéticos. Nada aquí demuestra detección de ataques actuales o desconocidos.
- La prueba comparte con el entrenamiento combinaciones de predictores (sección 6.5) y un mismo proceso de generación: no equivale a datos de otra red. `sttl`, la variable más predictiva en este laboratorio, puede no serlo en otra.
- Siete variables `ct_*` cuentan conexiones en una ventana de 100 «according to the last time» (`ltime`, fin del flujo). No está documentado si la ventana es solo pasada ni si se calculó antes de separar las particiones: su disponibilidad al predecir y la independencia entre particiones quedan sin verificar (anexo F).
- La evaluación y la aplicación puntúan flujos ya terminados (duración, bytes y `state` solo se conocen al cerrarlos).
- Los scores no están calibrados (se llaman «probabilidad» solo por salir de `predict_proba`), y la regla de umbral maximiza F1 en validación: no representa el coste de ninguna organización.
- La búsqueda de hiperparámetros fue aleatoria y con presupuesto acotado, y el bootstrap supone filas independientes, lo que los registros repetidos no cumplen del todo.
- La parada temprana del MLP valida sin agrupar duplicados (47.4 % de su validación interna tiene una coincidencia exacta); solo afecta al MLP, que no es el campeón (anexo F).
- Posteriores a la evaluación en prueba y sin efecto en campeón ni umbral: la variante «pesos de clase» de LightGBM (tabla 8) y la sensibilidad de la sección 6.5.

## 8. Conclusiones y trabajo futuro
1. Con un protocolo común y sin fugas detectadas, Gradient Boosting alcanza en la prueba oficial AP 0.9872, F1 macro 0.8663, recall de ataque 98.7 % y FPR 26.8 %.
2. La elección de modelo importa menos que la del umbral: los mejores modelos son prácticamente indistinguibles en AP.
3. El error que domina es la falsa alarma sobre tráfico normal, y crece al pasar de validación a prueba.
4. Identificar la familia del ataque es un problema distinto y bastante más difícil, sobre todo para las familias pequeñas.
5. Las coincidencias de predictores entre particiones inflan algo la prueba oficial; hay que medirlas y declararlas.

Trabajo futuro: calibrar probabilidades y fijar el umbral con una matriz de costes; evaluar en otro dataset (por ejemplo CIC-IDS2017); probar SMOTENC; y una partición temporal con la versión completa, que conserva las marcas de tiempo.

## Referencias
1. Moustafa, N., y Slay, J. (2015). UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set). *Military Communications and Information Systems Conference (MilCIS)*, IEEE. doi:10.1109/MilCIS.2015.7348942
2. Moustafa, N., y Slay, J. (2016). The evaluation of Network Anomaly Detection Systems: Statistical analysis of the UNSW-NB15 data set and the comparison with the KDD99 data set. *Information Security Journal: A Global Perspective*, 25(1–3), 18–31. doi:10.1080/19393555.2015.1125974
3. UNSW Canberra. The UNSW-NB15 Dataset. https://research.unsw.edu.au/projects/unsw-nb15-dataset (consulta: 15/11/2026).
4. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
5. scikit-learn 1.9.1, guía de usuario: Common pitfalls and recommended practices; Metrics and scoring; Cross-validation. https://scikit-learn.org/stable/
6. Lemaître, G., Nogueira, F., y Aridas, C. (2017). Imbalanced-learn. *Journal of Machine Learning Research*, 18(17), 1–5. Versión 0.14.2: Common pitfalls. https://imbalanced-learn.org/stable/

\newpage
## Anexo A. Configuraciones congeladas
<!-- widths: 1.8,4.6,0.9,0.8,0.9,1,0.7 -->
| Modelo | Hiperparámetros elegidos | AP valid. | Umbral | Ajuste (s) | ms por 1,000 | MB |
|---|---|---|---|---|---|---|
| LightGBM † | colsample_bytree=0.7, learning_rate=0.05, n_estimators=400, num_leaves=63, subsample=0.7, subsample_freq=1 | 0.9969 | 0.505 | 5.0 | 26.33 | 1.21 |
| XGBoost † | colsample_bytree=0.7, learning_rate=0.05, max_depth=8, n_estimators=400, subsample=0.7 | 0.9968 | 0.509 | 16.0 | 5.38 | 1.03 |
| HistGradientBoosting | class_weight=balanced, l2_regularization=1.0, learning_rate=0.2, max_iter=200, max_leaf_nodes=63 | 0.9967 | 0.327 | 9.7 | 4.96 | 0.68 |
| Random Forest | class_weight=balanced, max_depth=None, max_features=0.3, min_samples_leaf=5, n_estimators=200 | 0.9967 | 0.374 | 60.1 | 12.05 | 16.08 |
| Extra Trees | class_weight=None, max_depth=None, max_features=0.5, min_samples_leaf=2, n_estimators=200 | 0.9965 | 0.507 | 90.8 | 14.05 | 42.67 |
| **Gradient Boosting** | learning_rate=0.1, max_depth=5, n_estimators=100, subsample=1.0 | 0.9958 | 0.498 | 109.8 | 2.97 | 0.14 |
| MLP | alpha=0.0001, hidden_layer_sizes=[64, 32], learning_rate_init=0.003 | 0.9955 | 0.472 | 5.2 | 1.76 | 0.34 |
| k-NN | n_neighbors=41, p=1, weights=distance | 0.9953 | 0.443 | 0.7 | 3119.16 | 16.33 |
| AdaBoost | estimator__max_depth=2, learning_rate=1.0, n_estimators=200 | 0.9943 | 0.494 | 114.5 | 30.61 | 0.05 |
| Regresión logística | C=100, class_weight=balanced | 0.9936 | 0.203 | 16.8 | 1.52 | 0.01 |
| SVM lineal | C=10, class_weight=balanced | 0.9934 | -0.313 | 5.2 | 1.44 | 0.01 |
| Árbol de decisión | class_weight=None, max_depth=20, min_samples_leaf=50 | 0.9928 | 0.446 | 2.0 | 1.22 | 0.03 |
| SGD (log-loss) | alpha=0.0001, class_weight=balanced, penalty=l1 | 0.9928 | 0.286 | 4.3 | 1.41 | 0.01 |
| Naive Bayes gaussiano | var_smoothing=1e-06 | 0.9651 | 0.000 | 0.8 | 2.36 | 0.01 |
| Dummy (baseline) | strategy=prior | 0.6806 | 0.681 | 0.6 | 1.05 | 0.00 |

Tiempos medidos en arm (macOS-26.5.2-arm64-arm-64bit), un proceso; predicción sobre un lote de 35,068 filas; tamaño del pipeline comprimido en disco. Ningún ajuste final emitió avisos de convergencia.

## Anexo B. Benchmark exploratorio
<!-- widths: 2,1.6,1,1,1.2,1.2 -->
| Modelo | AP (media ± desv.) | ROC-AUC | F1 macro | Ajuste (s/fold) | Puntuar (s/fold) |
|---|---|---|---|---|---|
| XGBoost | 0.9958 ± 0.0001 | 0.9912 | 0.9414 | 1.0 | 0.1 |
| LightGBM | 0.9958 ± 0.0001 | 0.9911 | 0.9418 | 0.8 | 0.4 |
| Random Forest | 0.9958 ± 0.0001 | 0.9911 | 0.9408 | 2.9 | 0.2 |
| Extra Trees | 0.9956 ± 0.0002 | 0.9908 | 0.9384 | 2.6 | 0.2 |
| HistGradientBoosting | 0.9956 ± 0.0000 | 0.9909 | 0.9411 | 3.6 | 0.2 |
| Gradient Boosting | 0.9954 ± 0.0002 | 0.9904 | 0.9393 | 10.9 | 0.1 |
| AdaBoost | 0.9948 ± 0.0003 | 0.9891 | 0.9343 | 11.0 | 0.5 |
| MLP | 0.9947 ± 0.0004 | 0.9890 | 0.9362 | 0.7 | 0.1 |
| k-NN | 0.9942 ± 0.0001 | 0.9891 | 0.9366 | 0.1 | 11.0 |
| Regresión logística | 0.9937 ± 0.0000 | 0.9872 | 0.9263 | 0.6 | 0.0 |
| SVM lineal | 0.9934 ± 0.0000 | 0.9867 | 0.9259 | 0.4 | 0.0 |
| SVC RBF | 0.9926 ± 0.0011 | 0.9863 | 0.9296 | 3.7 | 6.8 |
| SGD (log-loss) | 0.9924 ± 0.0006 | 0.9851 | 0.9279 | 0.8 | 0.0 |
| Árbol de decisión | 0.9905 ± 0.0014 | 0.9846 | 0.9194 | 0.2 | 0.0 |
| Naive Bayes gaussiano | 0.9650 ± 0.0034 | 0.9310 | 0.6768 | 0.1 | 0.1 |
| Dummy (baseline) | 0.6806 ± 0.0000 | 0.5000 | 0.4050 | 0.1 | 0.0 |

Muestra fija de 30,000 filas de desarrollo, 3 folds comunes, 8 configuraciones por modelo. Sirvió para medir costes y dimensionar la búsqueda final. No es comparable con la tabla 3 (tamaños de entrenamiento distintos). SVC con kernel RBF solo se evaluó aquí: su coste crece de forma cuadrática con el número de filas.

## Anexo C. Multiclase: detalle por familia
<!-- widths: 2,1,1,1,1 -->
| Familia | Precisión | Recall | F1 | Soporte |
|---|---|---|---|---|
| Analysis | 0.012 | 0.019 | 0.015 | 677 |
| Backdoor | 0.052 | 0.515 | 0.094 | 583 |
| DoS | 0.379 | 0.258 | 0.307 | 4,089 |
| Exploits | 0.751 | 0.665 | 0.706 | 11,132 |
| Fuzzers | 0.282 | 0.573 | 0.378 | 6,062 |
| Generic | 0.998 | 0.970 | 0.984 | 18,871 |
| Normal | 0.967 | 0.734 | 0.834 | 37,000 |
| Reconnaissance | 0.920 | 0.814 | 0.863 | 3,496 |
| Shellcode | 0.301 | 0.812 | 0.440 | 378 |
| Worms | 0.673 | 0.795 | 0.729 | 44 |

Random Forest en prueba. Ninguna clase se omite.

![Figura C1. Matriz de confusión multiclase en prueba, normalizada por clase real.](figures/res_multiclase.png){w=140}
## Anexo D. Reproducibilidad
Semilla 42. Python 3.12.4, scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.1, imbalanced-learn 0.14.2. Protocolo congelado el 2026-11-16T05:16:10+00:00. Una semilla fija no garantiza resultados idénticos bit a bit en otra plataforma o versión.

Orden de ejecución de `python proyecto_final.py --stage <etapa>`: audit, eda, benchmark, tune, freeze, evaluate, sensitivity, report. Los índices de las particiones están en `artifacts/splits.npz`; las predicciones por registro, en `results/predictions_test.csv.gz`; el registro de evaluaciones sobre prueba, en `results/evaluation_log.json`. Para una revisión en segundos sin reentrenar: `--stage demo` (campeón congelado sobre registros de demo) y `--stage quick` (tres modelos sobre una muestra de entrenamiento); ver README.

**Ejecuciones posteriores al experimento original.** `results/search_binary_final.csv` contiene 130 filas: 129 del experimento original y 1 añadida(s) después de la congelación (2026-11-16T05:16:10+00:00), al relanzarse la búsqueda por accidente: k-NN (n_neighbors=21, p=2, weights=distance), 2026-11-17T02:43:59+00:00. Se conservan en el archivo, pero quedan fuera de todas las tablas y recuentos de este reporte por su fecha de ejecución, no por su resultado: no formaron parte de la búsqueda de la que salió lo congelado.

## Anexo E. Figuras complementarias
![Figura E1. Categorías más frecuentes y proporción de ataque en cada una (entrenamiento).](figures/eda_categoricas.png){w=140}
![Figura E2. Recall, precisión, F1 y FPR del campeón en validación según el umbral.](figures/res_umbral.png){w=115}
![Figura E3. F1 macro y AP en resustitución, validación y prueba.](figures/res_train_val_test.png){w=150}
![Figura E4. Recall del campeón por familia de ataque en prueba; para Normal se muestra la especificidad.](figures/res_familias.png){w=115}
![Figura E5. Importancia por permutación en validación (15 variables principales; barras de error: desviación entre repeticiones).](figures/res_importancia.png){w=95}
![Figura E6. Correlación de Spearman entre las 39 variables numéricas (desarrollo). Los bloques rojos son grupos de variables redundantes.](figures/eda_correlacion.png){w=135}
![Figura E7. Correlación de Spearman de cada variable numérica con la etiqueta (desarrollo); no implica causalidad.](figures/eda_objetivo.png){w=160}
![Figura E8. Valores faltantes (ninguno) y proporción de ceros por variable numérica (desarrollo).](figures/eda_faltantes_ceros.png){w=160}
## Anexo F. Coincidencias de predictores y límites del control de fugas
**Criterios.** *Exacta:* los 42 predictores idénticos, valor a valor, a los de alguna fila del CSV oficial de entrenamiento (desarrollo + validación); no intervienen `id`, `label` ni `attack_cat`. Hay 8,541 filas y 1,302 combinaciones distintas. Los CSV no incluyen IP, puertos ni marcas de tiempo: no permiten saber si una coincidencia es la misma conexión repetida o dos conexiones distintas con los mismos valores. *Aproximada (exploratoria):* las 39 variables numéricas se redondean a una cifra significativa (redondeo a la mitad par; el 0 se conserva) y `proto`, `service`, `state` se comparan exactamente. Puede agrupar flujos distintos: `sttl` 252 y 254 se vuelven 300, y conteos `ct_*` de 15 a 25 se vuelven 20. Toda coincidencia exacta es también aproximada; 8,596 filas lo son sin ser exactas. El criterio se fijó en la auditoría de fugas antes de calcularlo; allí se unió con un nivel de dos cifras, que aquí se omite (cambia 5 de 82,332 filas).

<!-- widths: 2.7,0.9,0.9,0.9,0.9,0.8,0.9,1,0.8 -->
| Corte de prueba | Filas | Ataques | Normales | % ataque | AP | F1 macro | Recall ataque | FPR |
|---|---|---|---|---|---|---|---|---|
| Prueba oficial | 82,332 | 45,332 | 37,000 | 55.1 % | 0.9872 | 0.8663 | 0.9873 | 0.2682 |
| **Sin coincidencias exactas** | 73,791 | 38,263 | 35,528 | 51.9 % | 0.9833 | 0.8611 | 0.9853 | 0.2655 |
| Sin exactas ni aproximadas (exploratorio) | 65,195 | 30,414 | 34,781 | 46.7 % | 0.9751 | 0.8499 | 0.9824 | 0.2647 |
| Solo exactas | 8,541 | 7,069 | 1,472 | 82.8 % | 0.9998 | 0.8808 | 0.9983 | 0.3336 |
| Solo aproximadas (sin las exactas) | 8,596 | 7,849 | 747 | 91.3 % | 0.9998 | 0.8927 | 0.9963 | 0.3052 |

Tabla F1. Gradient Boosting en todos los cortes. Oficial = solo exactas + solo aproximadas + sin exactas ni aproximadas; los conteos se verifican al generar `results/sensibilidad_coincidencias.csv`.

<!-- widths: 2.2,1.2,1.1,1.5,1.1,1.1,1.5 -->
| Modelo | F1 macro: oficial | sin exactas | sin exactas ni aprox. | AP: oficial | sin exactas | sin exactas ni aprox. |
|---|---|---|---|---|---|---|
| LightGBM † | 0.8687 | 0.8642 | 0.8545 | 0.9882 | 0.9845 | 0.9771 |
| XGBoost † | 0.8696 | 0.8650 | 0.8551 | 0.9882 | 0.9845 | 0.9771 |
| HistGradientBoosting | 0.8581 | 0.8528 | 0.8433 | 0.9870 | 0.9827 | 0.9746 |
| Random Forest | 0.8677 | 0.8624 | 0.8520 | 0.9883 | 0.9846 | 0.9772 |
| Extra Trees | 0.8595 | 0.8540 | 0.8445 | 0.9847 | 0.9804 | 0.9714 |
| **Gradient Boosting** | 0.8663 | 0.8611 | 0.8499 | 0.9872 | 0.9833 | 0.9751 |
| MLP | 0.8651 | 0.8599 | 0.8480 | 0.9868 | 0.9828 | 0.9742 |
| k-NN | 0.8454 | 0.8386 | 0.8245 | 0.9757 | 0.9756 | 0.9646 |
| AdaBoost | 0.8326 | 0.8239 | 0.8081 | 0.9803 | 0.9741 | 0.9612 |
| Regresión logística | 0.8066 | 0.7980 | 0.7822 | 0.9767 | 0.9701 | 0.9549 |
| SVM lineal | 0.8280 | 0.8200 | 0.8041 | 0.9751 | 0.9681 | 0.9523 |
| Árbol de decisión | 0.8498 | 0.8435 | 0.8312 | 0.9720 | 0.9648 | 0.9515 |
| SGD (log-loss) | 0.8173 | 0.8083 | 0.7916 | 0.9711 | 0.9633 | 0.9454 |
| Naive Bayes gaussiano | 0.7167 | 0.7038 | 0.6859 | 0.9124 | 0.8868 | 0.8357 |
| Dummy (baseline) | 0.3551 | 0.3415 | 0.3181 | 0.5506 | 0.5185 | 0.4665 |

Tabla F2. Todos los modelos, umbral congelado de validación de cada uno.

**Variables `ct_*`.** El diccionario oficial define `ct_srv_src`, `ct_srv_dst`, `ct_dst_ltm`, `ct_src_ltm`, `ct_src_dport_ltm`, `ct_dst_sport_ltm` y `ct_dst_src_ltm` como el número de conexiones con la misma dirección de origen o destino, servicio o puerto «in 100 connections according to the last time (26)»; la variable 26 es `ltime`, la marca de fin del flujo. No está documentado si esas 100 conexiones son solo anteriores a la actual, ni si los conteos se calcularon sobre la captura completa antes de separar entrenamiento y prueba. Las particiones no traen IP ni tiempos, así que no se pueden recalcular: quedan sin verificar su disponibilidad en el momento de predecir y la independencia entre particiones a través de ellas.

**Parada temprana del MLP.** `MLPClassifier(early_stopping=True)` aparta un 10 % de su entrenamiento, estratificado por la etiqueta y sin agrupar duplicados, para decidir cuándo parar. Simulando esa partición sobre desarrollo con cinco semillas, el 47.4 % de esa validación interna tiene una coincidencia exacta de predictores en el entrenamiento interno. Solo afecta al criterio de parada del MLP, que no es el campeón; no alcanza a los folds externos, a la validación de decisión ni a la prueba.

## Anexo G. Diccionario de variables
<!-- widths: 1.6,0.9,0.9,4.6 -->
<!-- align: LLLL -->
| Variable | Grupo | Tipo | Descripción |
|---|---|---|---|
| `dur` | Básica | Numérica | Duración total del flujo (s) |
| `proto` | Básica | Categórica | Protocolo de transporte (tcp, udp, …; 133 valores) |
| `service` | Básica | Categórica | Servicio de aplicación (http, ftp, dns, …); «-» si no es un servicio común |
| `state` | Básica | Categórica | Estado de la conexión según el protocolo (FIN, CON, INT, REQ, …) |
| `spkts` | Básica | Conteo | Paquetes de origen a destino |
| `dpkts` | Básica | Conteo | Paquetes de destino a origen |
| `sbytes` | Básica | Conteo | Bytes de origen a destino |
| `dbytes` | Básica | Conteo | Bytes de destino a origen |
| `rate` | Básica | Numérica | Tasa del flujo; no descrita en el diccionario oficial |
| `sttl` | Básica | Numérica | Time to live (TTL) de origen a destino |
| `dttl` | Básica | Numérica | Time to live (TTL) de destino a origen |
| `sload` | Básica | Numérica | Carga del origen (bits por segundo) |
| `dload` | Básica | Numérica | Carga del destino (bits por segundo) |
| `sloss` | Básica | Conteo | Paquetes del origen retransmitidos o descartados |
| `dloss` | Básica | Conteo | Paquetes del destino retransmitidos o descartados |
| `sinpkt` | Tiempo | Numérica | Tiempo entre llegadas de paquetes del origen (ms) |
| `dinpkt` | Tiempo | Numérica | Tiempo entre llegadas de paquetes del destino (ms) |
| `sjit` | Tiempo | Numérica | Jitter del origen (ms) |
| `djit` | Tiempo | Numérica | Jitter del destino (ms) |
| `swin` | Contenido | Numérica | Ventana TCP anunciada por el origen |
| `stcpb` | Contenido | Numérica | Número de secuencia TCP base del origen |
| `dtcpb` | Contenido | Numérica | Número de secuencia TCP base del destino |
| `dwin` | Contenido | Numérica | Ventana TCP anunciada por el destino |
| `tcprtt` | Tiempo | Numérica | Tiempo de ida y vuelta del establecimiento TCP (synack + ackdat) |
| `synack` | Tiempo | Numérica | Tiempo entre los paquetes SYN y SYN-ACK |
| `ackdat` | Tiempo | Numérica | Tiempo entre los paquetes SYN-ACK y ACK |
| `smean` | Contenido | Numérica | Tamaño medio de los paquetes enviados por el origen |
| `dmean` | Contenido | Numérica | Tamaño medio de los paquetes enviados por el destino |
| `trans_depth` | Contenido | Conteo | Profundidad de la transacción HTTP en la conexión (pipelining) |
| `response_body_len` | Contenido | Conteo | Tamaño sin comprimir del contenido que devuelve el servidor HTTP |
| `ct_srv_src` | Conexión | Conteo | Conexiones con el mismo servicio y origen entre las últimas 100 |
| `ct_state_ttl` | Conexión | Conteo | Indicador por estado según rangos de TTL de origen y destino |
| `ct_dst_ltm` | Conexión | Conteo | Conexiones al mismo destino entre las últimas 100 |
| `ct_src_dport_ltm` | Conexión | Conteo | Conexiones con el mismo origen y puerto de destino entre las últimas 100 |
| `ct_dst_sport_ltm` | Conexión | Conteo | Conexiones con el mismo destino y puerto de origen entre las últimas 100 |
| `ct_dst_src_ltm` | Conexión | Conteo | Conexiones con el mismo origen y destino entre las últimas 100 |
| `is_ftp_login` | Conexión | Binaria* | 1 si la sesión FTP se abrió con usuario y contraseña (*toma también 2 y 4) |
| `ct_ftp_cmd` | Conexión | Conteo | Flujos con un comando en la sesión FTP |
| `ct_flw_http_mthd` | Conexión | Conteo | Flujos con métodos HTTP como GET o POST |
| `ct_src_ltm` | Conexión | Conteo | Conexiones desde el mismo origen entre las últimas 100 |
| `ct_srv_dst` | Conexión | Conteo | Conexiones con el mismo servicio y destino entre las últimas 100 |
| `is_sm_ips_ports` | Conexión | Binaria | 1 si origen y destino tienen la misma IP y el mismo puerto |

Tabla G1. Los 42 predictores, en el orden del archivo: 15 básicas, 12 de conexión, 8 de contenido y 7 de tiempo. Descripciones traducidas del diccionario oficial (`NUSW-NB15_features.csv`); los grupos siguen ese diccionario. «Conteo» = entero no negativo; las 39 numéricas se transforman con log(1+x) y se estandarizan para los modelos sensibles a la escala (sección 3).

<!-- widths: 1.4,1.1,5.5 -->
<!-- align: LLL -->
| Columna | Tipo | Uso |
|---|---|---|
| `id` | Identificador | Número de fila. Excluido: el archivo está ordenado por clase y por sí solo da AUC 0.95 |
| `attack_cat` | Categórica | Familia de ataque (9 familias y Normal). Objetivo de la extensión multiclase |
| `label` | Binaria | Objetivo: 0 = normal, 1 = ataque |

Tabla G2. Columnas del archivo que no son predictores.

## Anexo H. Métricas en entrenamiento y validación
<!-- widths: 2.3,1,1,1,1,1,1,1,1,1 -->
| Modelo | Acc. | Prec. | Recall | F1 ataque | F1 macro | F1 pond. | AUC | AP | FPR |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM † | 0.9808 | 0.9811 | 0.9909 | 0.9860 | 0.9778 | 0.9807 | 0.9985 | 0.9993 | 0.0407 |
| XGBoost † | 0.9774 | 0.9789 | 0.9880 | 0.9835 | 0.9738 | 0.9773 | 0.9979 | 0.9990 | 0.0453 |
| HistGradientBoosting | 0.9868 | 0.9862 | 0.9944 | 0.9903 | 0.9847 | 0.9867 | 0.9993 | 0.9997 | 0.0296 |
| Random Forest | 0.9853 | 0.9848 | 0.9937 | 0.9892 | 0.9830 | 0.9852 | 0.9992 | 0.9996 | 0.0328 |
| Extra Trees | 0.9970 | 0.9966 | 0.9990 | 0.9978 | 0.9966 | 0.9970 | 1.0000 | 1.0000 | 0.0072 |
| **Gradient Boosting** | 0.9561 | 0.9566 | 0.9799 | 0.9681 | 0.9488 | 0.9557 | 0.9929 | 0.9966 | 0.0947 |
| MLP | 0.9496 | 0.9525 | 0.9746 | 0.9634 | 0.9413 | 0.9493 | 0.9914 | 0.9959 | 0.1035 |
| k-NN | 0.9982 | 0.9979 | 0.9995 | 0.9987 | 0.9979 | 0.9982 | 1.0000 | 1.0000 | 0.0045 |
| AdaBoost | 0.9424 | 0.9364 | 0.9820 | 0.9587 | 0.9317 | 0.9415 | 0.9889 | 0.9947 | 0.1421 |
| Regresión logística | 0.9381 | 0.9240 | 0.9906 | 0.9561 | 0.9256 | 0.9366 | 0.9873 | 0.9937 | 0.1737 |
| SVM lineal | 0.9403 | 0.9376 | 0.9773 | 0.9571 | 0.9296 | 0.9395 | 0.9870 | 0.9933 | 0.1385 |
| Árbol de decisión | 0.9543 | 0.9530 | 0.9812 | 0.9669 | 0.9465 | 0.9539 | 0.9933 | 0.9968 | 0.1032 |
| SGD (log-loss) | 0.9374 | 0.9344 | 0.9767 | 0.9551 | 0.9261 | 0.9366 | 0.9854 | 0.9926 | 0.1462 |
| Naive Bayes gaussiano | 0.8834 | 0.8801 | 0.9595 | 0.9181 | 0.8581 | 0.8797 | 0.9317 | 0.9661 | 0.2787 |
| Dummy (baseline) | 0.6806 | 0.6806 | 1.0000 | 0.8100 | 0.4050 | 0.5513 | 0.5000 | 0.6806 | 1.0000 |

Tabla H1. Entrenamiento (resustitución): cada modelo congelado evaluado sobre las 140,273 filas de desarrollo con las que se ajustó. Umbral elegido en validación para cada modelo; mismas columnas que la tabla 4 (prueba).

<!-- widths: 2.3,1,1,1,1,1,1,1,1,1 -->
| Modelo | Acc. | Prec. | Recall | F1 ataque | F1 macro | F1 pond. | AUC | AP | FPR |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM † | 0.9574 | 0.9615 | 0.9765 | 0.9690 | 0.9506 | 0.9572 | 0.9935 | 0.9969 | 0.0833 |
| XGBoost † | 0.9563 | 0.9603 | 0.9762 | 0.9682 | 0.9493 | 0.9561 | 0.9933 | 0.9968 | 0.0860 |
| HistGradientBoosting | 0.9561 | 0.9570 | 0.9796 | 0.9681 | 0.9488 | 0.9558 | 0.9931 | 0.9967 | 0.0938 |
| Random Forest | 0.9546 | 0.9569 | 0.9772 | 0.9670 | 0.9471 | 0.9543 | 0.9931 | 0.9967 | 0.0938 |
| Extra Trees | 0.9561 | 0.9606 | 0.9756 | 0.9680 | 0.9491 | 0.9559 | 0.9929 | 0.9965 | 0.0854 |
| **Gradient Boosting** | 0.9514 | 0.9525 | 0.9773 | 0.9647 | 0.9432 | 0.9510 | 0.9913 | 0.9958 | 0.1039 |
| MLP | 0.9480 | 0.9506 | 0.9743 | 0.9623 | 0.9394 | 0.9477 | 0.9905 | 0.9955 | 0.1079 |
| k-NN | 0.9508 | 0.9486 | 0.9809 | 0.9645 | 0.9423 | 0.9503 | 0.9911 | 0.9953 | 0.1132 |
| AdaBoost | 0.9435 | 0.9372 | 0.9827 | 0.9594 | 0.9330 | 0.9426 | 0.9883 | 0.9943 | 0.1403 |
| Regresión logística | 0.9389 | 0.9253 | 0.9902 | 0.9567 | 0.9267 | 0.9375 | 0.9868 | 0.9936 | 0.1703 |
| SVM lineal | 0.9392 | 0.9391 | 0.9738 | 0.9561 | 0.9285 | 0.9385 | 0.9864 | 0.9934 | 0.1346 |
| Árbol de decisión | 0.9472 | 0.9479 | 0.9760 | 0.9618 | 0.9382 | 0.9467 | 0.9879 | 0.9928 | 0.1143 |
| SGD (log-loss) | 0.9391 | 0.9359 | 0.9774 | 0.9562 | 0.9281 | 0.9382 | 0.9856 | 0.9928 | 0.1426 |
| Naive Bayes gaussiano | 0.8836 | 0.8825 | 0.9563 | 0.9179 | 0.8590 | 0.8803 | 0.9289 | 0.9651 | 0.2712 |
| Dummy (baseline) | 0.6806 | 0.6806 | 1.0000 | 0.8100 | 0.4050 | 0.5513 | 0.5000 | 0.6806 | 1.0000 |

Tabla H2. Validación de decisión (35,068 filas), donde se eligieron campeón y umbrales. Umbral elegido en validación para cada modelo; mismas columnas que la tabla 4 (prueba).

HistGradientBoosting, Random Forest, Extra Trees y k-NN casi memorizan el desarrollo (F1 macro ≥ 0.98 en resustitución). Por eso los modelos se comparan con validación cruzada, validación y prueba, nunca con estas cifras; la diferencia entre resustitución y prueba de cada modelo está en la tabla 6 y la figura E3.

