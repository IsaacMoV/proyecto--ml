# Preguntas y respuestas para la defensa oral

Respuestas cortas que todo el equipo debería poder dar con sus propias palabras. Las cifras salen de
`results/` y del reporte; si se vuelve a ejecutar el proyecto, hay que actualizarlas (ver la tabla
de cifras clave al final).

## Datos

**¿De dónde salen los datos y por qué son válidos para el curso?**
UNSW-NB15, de UNSW Canberra (Moustafa y Slay, 2015). Usamos las particiones oficiales: 175,341
registros de entrenamiento y 82,332 de prueba, con 42 predictores. Es una fuente documentada, de uso
académico libre, muy por encima del mínimo de 500 registros y 5 variables.

**¿Por qué 42 predictores si el dataset tiene 49 variables?**
Las 49 son de la versión completa. Las particiones no traen IP, puertos ni marcas de tiempo, y
añaden `id` y `rate`. Contamos las columnas del archivo en vez de copiar la descripción. De 45
columnas quitamos `id`, `label` y `attack_cat`.

**¿Por qué quitan `id`? Es solo un número de fila.**
Porque el archivo está ordenado por clase. Solo con `id` se obtiene un AUC de 0.95 en
entrenamiento. Un modelo que lo usara parecería excelente y no habría aprendido nada del tráfico.

**¿Qué hicieron con los valores atípicos?**
No los eliminamos. En tráfico de red un valor extremo puede ser justo el ataque (una ráfaga, un
flujo enorme). Los cuantificamos en la exploración y, para los modelos sensibles a la escala,
aplicamos log(1+x) y estandarización, que reducen su peso sin borrar registros.

**¿Y los valores faltantes?**
No hay ninguno. El guion `-` en `service` no es un faltante: el diccionario lo define como «servicio
poco usado», así que lo tratamos como una categoría más.

**¿El dataset está desbalanceado?**
Sí, pero al revés de lo habitual: en entrenamiento el 68 % son ataques y en prueba el 55 %. La
clase minoritaria es el tráfico normal. Por eso reportamos especificidad y FPR, no solo recall.

## Fugas de información

**¿Qué es una fuga y cuáles controlaron?**
Es cuando el modelo ve durante el entrenamiento información que no tendría al predecir. Tres tipos:
1. *Por etiqueta*: una columna que revela la respuesta (`attack_cat`, `label`, `id`).
2. *Por transformación*: calcular medias, medianas o categorías con todo el conjunto antes de
   dividir. Lo evitamos metiendo el preprocesamiento en un `Pipeline` que se ajusta dentro de cada
   fold.
3. *Por duplicados*: 74,301 filas de entrenamiento repiten predictores. Si una copia cae en
   entrenamiento y otra en validación, el modelo «ya vio» ese registro. Lo evitamos agrupando los
   duplicados para que siempre queden del mismo lado.

**Hay filas de prueba idénticas a filas de entrenamiento. ¿Eso es data leakage?**
No en sentido estricto. Fuga es que información de prueba (o de la etiqueta) entre en el
entrenamiento o en alguna decisión, y eso no ocurrió: hiperparámetros, campeón y umbral se eligieron
sin mirar la prueba, que se evaluó una sola vez. Lo que hay es **solapamiento entre particiones**:
8,541 filas de prueba (10.4 %) tienen sus 42 predictores idénticos a los de alguna fila del CSV
oficial de entrenamiento. De ellas, 6,909 coinciden con el subconjunto de desarrollo, con el que se
ajustó el campeón, y 1,632 solo con la validación de decisión. En esas filas el modelo mide en parte
memoria, no generalización, y eso infla un poco la cifra oficial. Los propios CSV oficiales ya vienen
así; no lo provocamos nosotros.

**¿Son la misma conexión copiada?**
No lo sabemos, y por eso hablamos de «coincidencias de predictores» y no de «duplicados». Los CSV no
traen IP, puertos ni marcas de tiempo, así que no se puede distinguir una conexión repetida de dos
conexiones distintas con los mismos valores. En tráfico de laboratorio es normal: una misma
herramienta de ataque genera flujos idénticos.

**¿Cuánto cambian las cifras?** (tabla 7 del reporte; `results/sensibilidad_coincidencias.csv`)
- Prueba oficial: AP 0.9872, F1 macro 0.8663, FPR 0.268. Es la cifra comparable con el benchmark.
- Sin coincidencias exactas: AP 0.9833, F1 macro 0.8611. **Esta es nuestra referencia prudente.**
- Sin exactas ni aproximadas (exploratorio): AP 0.9751, F1 macro 0.8499.
- La FPR casi no cambia (0.268 → 0.265): las falsas alarmas no vienen de las coincidencias.

**¿Por qué no quitaron de entrenamiento las filas que aparecen en prueba?**
Porque para saber cuáles quitar habría que mirar la prueba, y eso sí sería usarla para modificar el
entrenamiento. Además rompería la comparabilidad con el benchmark publicado. Tampoco juntamos ambos
CSV para volver a partirlos, por la misma razón. Lo correcto es dejar la prueba oficial intacta y
reportar la sensibilidad.

**¿Qué es una coincidencia «aproximada» y por qué es solo exploratoria?**
Redondeamos las 39 variables numéricas a una cifra significativa y comparamos `proto`, `service` y
`state` exactamente. Sirve para ver si la dependencia va más allá de la igualdad exacta, pero es un
criterio grueso: junta `sttl` 252 y 254 (ambos → 300) o conteos de 15 a 25 (→ 20), así que puede
agrupar flujos distintos. Por eso no lo usamos como cifra principal.

**¿La caída a 0.850 de F1 macro es toda memorización?**
No. Más del 80 % de las filas con coincidencia son ataques, así que al quitarlas la prevalencia pasa
de 55.1 % a 46.7 % y cambian los ejemplos que quedan. AP y F1 macro dependen de esa mezcla: el
baseline Dummy, que no aprende nada, también baja de F1 macro 0.355 a 0.318 sin haber memorizado
nada.

**¿Y dentro del entrenamiento?**
Ahí sí podíamos controlarlo: la validación y los folds se hacen agrupando registros con predictores
idénticos, así que un duplicado nunca queda a ambos lados. La única excepción es la parada temprana
del MLP: scikit-learn aparta un 10 % interno sin agrupar, y en una simulación sobre desarrollo el
47.4 % de esa validación interna tiene un gemelo exacto en el entrenamiento interno. Solo afecta a
cuándo deja de entrenar el MLP, que no es el campeón; no toca los folds, la validación ni la prueba.

**¿Hay otras formas de dependencia que no puedan descartar?**
Sí, dos, y las declaramos. (1) Las siete variables `ct_*` cuentan conexiones «in 100 connections
according to the last time», donde *last time* es `ltime` (fin del flujo). No está documentado si
esa ventana es solo hacia atrás ni si se calculó antes de separar entrenamiento y prueba; sin IP ni
tiempos no lo podemos recalcular. (2) `sttl` es muy predictiva en este laboratorio, pero nada indica
que lo sea en otra red.

**¿El modelo detecta ataques mientras ocurren?**
No lo afirmamos. Duración, bytes, paquetes y `state` solo se conocen al cerrar el flujo: el modelo,
la evaluación y la app puntúan flujos ya terminados.

**¿Analizaron algo después de ver la prueba?**
Sí, y lo declaramos: la variante «pesos de clase» de LightGBM en la ablación de desbalance (validación
cruzada en desarrollo) y esta sensibilidad a coincidencias (con las predicciones ya guardadas).
Ninguna cambió el campeón ni el umbral.

## Protocolo

**¿Por qué tres conjuntos (desarrollo, validación y prueba)?**
Cada decisión necesita datos que no se hayan usado para la decisión anterior. Con desarrollo
elegimos hiperparámetros (validación cruzada); con validación elegimos el modelo y el umbral; con
prueba medimos una sola vez lo ya decidido.

**¿Por qué no eligieron el modelo con mejor resultado en prueba?**
Porque entonces la prueba dejaría de ser independiente: estaríamos escogiendo el modelo al que le
fue bien por suerte en esos datos, y la cifra reportada sería optimista. El campeón se eligió en
validación y se mantuvo aunque otro modelo saliera unas milésimas mejor en prueba.

**¿Qué significa que «congelaron» el protocolo?**
Antes de abrir la prueba guardamos los modelos, sus umbrales y las reglas, con un hash de cada
archivo. El programa de evaluación comprueba esos hashes y no ajusta nada. Si alguien recongela
después de evaluar, queda registrado.

**¿Por qué no reentrenaron el modelo final con todos los datos de entrenamiento?**
Porque el umbral se eligió para el modelo entrenado en desarrollo. Reentrenar daría otro modelo,
con otros scores, y el umbral ya no tendría respaldo.

**¿Las medias de validación cruzada son el desempeño esperado?**
No. Son el máximo entre varias configuraciones probadas sobre los mismos datos, así que son
optimistas. Y la desviación entre folds mide dispersión, no es un intervalo de confianza.

**¿Cómo garantizan que la comparación entre modelos es justa?**
Mismos datos, mismos folds (guardados en disco), misma métrica, mismo procedimiento de búsqueda y
presupuestos declarados. Lo que sí cambia es el preprocesamiento, porque cada familia necesita el
suyo: escalar ayuda a una regresión logística y no hace falta en un árbol.

## Métricas

**¿Por qué accuracy no basta?**
Un modelo que siempre dice «ataque» acierta el 68 % en entrenamiento y no sirve para nada. Accuracy
mezcla los dos errores, y aquí cuestan distinto.

**¿Qué diferencia hay entre AP y ROC-AUC?**
Las dos miden qué tan bien ordena el modelo, sin depender del umbral. ROC-AUC compara recall contra
FPR; AP resume la curva precisión-recall, es decir, se fija en qué tan limpias son las alertas.
Usamos AP para seleccionar y reportamos ambas.

**¿AP es el área bajo la curva precisión-recall?**
Es una suma ponderada de precisiones, AP = Σ (Rₙ − Rₙ₋₁)·Pₙ, sin interpolar. No es lo mismo que
integrar la curva por trapecios, que suele dar un valor más optimista.

**¿F1 macro o ponderado?**
Macro promedia el F1 de cada clase por igual, así que castiga fallar en la clase pequeña.
Ponderado da más peso a la clase grande. Reportamos los dos; en multiclase la diferencia es grande
porque hay familias con muy pocos registros.

**¿Cómo eligieron el umbral?**
En validación, el que maximiza el F1 de la clase ataque; si hay empate, el de menor FPR. Es una
regla académica fijada de antemano. En una organización real se elegiría según cuánto cuesta una
falsa alarma frente a un ataque no detectado.

**Si cambio el umbral, ¿cambian AP y ROC-AUC?**
No. Dependen solo del orden de los scores. Cambian recall, precisión, FPR y F1.

**¿El score es una probabilidad?**
Es la salida de `predict_proba`, sin calibrar. La usamos para ordenar y umbralizar; no afirmamos
que un 0.8 signifique 80 % de probabilidad real. En SVM lineal ni siquiera es una probabilidad: es
una distancia al hiperplano.

## Modelos

**¿Por qué tantos modelos tienen resultados casi iguales?**
Porque separar ataque de normal en este dataset es fácil para casi cualquier modelo razonable;
unas pocas variables (`sttl`, `ct_state_ttl`) ya separan mucho. Las diferencias reales están en el
punto de operación y en el coste (tiempo y tamaño).

**¿Por qué Naive Bayes sale tan mal?**
Supone que las variables son independientes dentro de cada clase, y aquí hay muchas casi
duplicadas (14 pares con correlación de Spearman ≥ 0.95). Cuenta la misma evidencia varias veces y
sus probabilidades se van a los extremos.

**¿Por qué HistGradientBoosting usa las categóricas sin one-hot?**
Porque las admite de forma nativa: busca la mejor partición de categorías directamente. Evita crear
más de cien columnas para `proto`.

**¿Qué hicieron con el desbalance?**
Comparamos tres opciones en los dos mejores modelos: nada, pesos de clase y sobremuestreo
aleatorio dentro de cada fold. El ordenamiento (AP) casi no cambia; cambia el equilibrio entre
recall y especificidad, que es lo mismo que se consigue moviendo el umbral.

**¿Por qué no usaron SMOTE?**
SMOTE interpola entre vecinos. Sobre variables one-hot crearía categorías fraccionarias («0.3 de
TCP»), que no existen. La variante correcta para datos mixtos es SMOTENC; la dejamos como trabajo
futuro y usamos sobremuestreo aleatorio, que no inventa registros.

## Interpretación

**¿Las variables importantes causan los ataques?**
No. La importancia por permutación dice qué usa el modelo para predecir en estos datos. Es una
asociación; además, en un dataset generado en laboratorio, variables como el TTL pueden reflejar
cómo se montó el experimento más que una propiedad de los ataques.

**¿Por qué una variable correlacionada con otra aparece con poca importancia?**
Al permutar una, el modelo todavía tiene la otra con casi la misma información, así que el
desempeño apenas cae. La importancia se reparte entre las variables redundantes.

**¿Qué familias son más difíciles?**
Ver la tabla de cifras clave. En general, las que se parecen al tráfico normal y las que tienen muy
pocos ejemplos.

## Aplicación y límites

**¿La app detecta ataques en la red del salón?**
No. Reproduce registros del conjunto de prueba y ejecuta el modelo real sobre cada uno en el
momento. No captura tráfico, no inventa direcciones IP y no bloquea nada.

**¿La app entrena algo?**
No. Carga un pipeline ya entrenado y tablas ya calculadas. Los registros de demo vienen de la
partición de prueba, de filas que el modelo no vio.

**¿Serviría este modelo en una empresa hoy?**
No lo podemos afirmar. Los datos son de 2015, los ataques son sintéticos y el umbral se ajustó a
este dataset. Habría que reentrenar y recalibrar con tráfico del entorno real y vigilar su
desempeño en el tiempo.

**¿Qué mejorarían con más tiempo?**
Calibrar probabilidades, elegir el umbral con costes explícitos, validar en otro dataset y probar
una partición temporal con la versión completa.

## Tabla de cifras clave

Ejecución del 15 de noviembre de 2026 (semilla 42). Fuente: `results/metrics_final.csv`,
`results/family_detection_test.csv`, `results/metrics_multiclass.json`, `artifacts/final/frozen.json`,
`results/sensibilidad_coincidencias.csv`.

| Dato | Valor |
|---|---|
| Campeón | Gradient Boosting (100 árboles, profundidad 5, tasa de aprendizaje 0.1), umbral 0.498 |
| Empatados en validación (AP a ≤ 0.001) | HistGB 0.9967, Random Forest 0.9967, Extra Trees 0.9965, Gradient Boosting 0.9958 |
| Prueba: AP / ROC-AUC | 0.9872 / 0.9829 |
| Prueba: accuracy / F1 macro / F1 ponderado | 0.8725 / 0.8663 / 0.8692 |
| Prueba: recall, precisión y F1 de ataque | 0.9873 / 0.8185 / 0.8950 |
| Prueba: FPR / especificidad | 26.8 % / 73.2 % (9,924 falsas alarmas de 37,000 normales) |
| Prueba: ataques no detectados | 576 de 45,332 |
| Validación: F1 macro / FPR | 0.9432 / 10.4 % |
| Resustitución: F1 macro | 0.9488 |
| Coincidencias exactas de predictores test–train | 8,541 filas (6,909 con desarrollo; 1,632 solo con validación) |
| Prueba sin coincidencias exactas | F1 macro 0.8611, AP 0.9833, FPR 0.2655 (73,791 filas) |
| Prueba sin exactas ni aproximadas (exploratorio) | F1 macro 0.8499, AP 0.9751, FPR 0.2647 (65,195 filas; 46.7 % ataque) |
| Parada temprana del MLP | 47.4 % de su validación interna con gemelo exacto (simulación) |
| Baseline (Dummy) en prueba | accuracy 0.5506, F1 macro 0.3551 |
| Mejor AP en prueba (no elegido) | Random Forest, 0.9883 |
| Mejor AP en validación cruzada | LightGBM y XGBoost, 0.9969 (extensiones, fuera del núcleo) |
| Naive Bayes en validación cruzada | AP 0.9648, F1 macro 0.4695 |
| Familia más difícil (recall del campeón) | Fuzzers, 91.5 %; luego Worms 97.7 % (n = 44) y Analysis 98.1 % |
| Variable más importante | `sttl` (caída de AP 0.0999 al permutarla); la siguiente, `smean`, 0.0042 |
| Desbalance en LightGBM (CV) | AP 0.9969 en las tres variantes; especificidad 0.916 → 0.946 con pesos de clase |
| 20 variables en vez de 42 (LightGBM, CV) | AP 0.9969 → 0.9966 |
| Multiclase (Random Forest) en prueba | F1 macro 0.5350, F1 ponderado 0.7789, accuracy 0.7395 |
| Peores familias en multiclase | Analysis (F1 0.015), Backdoor (0.094), DoS (0.307) |

**¿Por qué la FPR sube de 10 % en validación a 27 % en prueba?**
Es el resultado más importante que hay que saber explicar. No es solo sobreajuste: la resustitución
y la validación quedan muy cerca (F1 macro 0.949 y 0.943). Lo que cambia es la partición: la prueba
oficial tiene otra mezcla de clases (55 % de ataques frente a 68 %) y su tráfico normal se parece
menos al de entrenamiento. Les pasa a todos los modelos, no solo al campeón. Un umbral ajustado en
una partición no se traslada bien a la otra.

**¿Por qué el campeón es Gradient Boosting si LightGBM o Random Forest sacan mejor cifra?**
LightGBM y XGBoost son extensiones fuera de scikit-learn y no compiten por el despliegue. Entre los
modelos del núcleo, cuatro quedan en empate práctico en validación, y la regla escrita antes de ver
los resultados elige el más rápido al predecir: Gradient Boosting (además, 0.14 MB). Que Random Forest saque
una milésima más en prueba no cambia nada: elegir con la prueba la invalidaría.

**¿Por qué k-NN solo tiene 2 configuraciones?**
Su búsqueda se cortó por presupuesto de tiempo: las dos configuraciones evaluadas tardaron unos 15
minutos cada una (30 min 46 s en total, con un presupuesto de 30). Está
marcado en la tabla 3 del reporte.
