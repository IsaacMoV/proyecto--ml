# Guion de demo (5–7 minutos)

Las cifras se leen de la pantalla, no de memoria: salen de los archivos de `results/`. La tabla de
cifras clave está al final de `docs/DEFENSA_ORAL.md`.

## Antes de empezar

- Abrir la app unos minutos antes (`python -m streamlit run app.py`, o el enlace público si el
  equipo ya lo desplegó). En **Resumen** debe decir «✅ Cargado».
- Tener descargado el CSV de ejemplo de la página **Analizar CSV**.
- Respaldo: la versión local funciona sin internet.

## Guion

| Tiempo | Página | Qué hacer | Qué decir |
|---|---|---|---|
| 0:00–0:45 | Resumen | Mostrar el modelo activo y las limitaciones | «Clasificamos flujos de red como normal o ataque con UNSW-NB15. Es un benchmark de laboratorio de 2015: la app reproduce registros del conjunto de prueba, no captura la red del salón.» |
| 0:45–2:15 | Monitor | Escenario **representativo**, pulsar Iniciar; subir la velocidad | «Cada registro que entra se manda al modelo en ese momento. Los contadores comparan la predicción con la etiqueta real, que el modelo no ve.» Señalar una falsa alarma y un ataque no detectado. |
| 2:15–3:00 | Monitor | Pausar; mover el umbral hacia arriba y hacia abajo | «Con un umbral más alto hay menos falsas alarmas y se escapan más ataques. El umbral oficial se eligió en validación y no cambia; esto es solo exploración.» |
| 3:00–3:45 | Monitor | Cambiar a **familias difíciles** | «Este escenario está armado a propósito con las familias que más cuestan; no es la mezcla real del dataset.» |
| 3:45–4:45 | Comparar modelos | Tabla final y curvas ROC / PR | «Todos los modelos usaron los mismos datos y folds. Casi todos ordenan muy bien; las diferencias están en el punto de operación, el tiempo y el tamaño. El campeón se eligió en validación, no por su cifra en prueba.» |
| 4:45–5:30 | Explicar | Importancia por permutación y un caso de error | «Esto dice qué usa el modelo para predecir, no qué causa un ataque.» |
| 5:30–6:15 | Analizar CSV | Subir el CSV de ejemplo; luego uno con una columna borrada | «La app valida el esquema antes de predecir y rechaza archivos incompatibles con un mensaje claro.» |
| 6:15–7:00 | Metodología | Mostrar el protocolo y el enlace al reporte | «Tres conjuntos: desarrollo para hiperparámetros, validación para modelo y umbral, prueba una sola vez. Controlamos fugas por etiqueta, por transformación y por duplicados.» |

## Si algo falla

- La app pública no despierta: usar la local.
- El monitor no avanza: Reiniciar; si sigue, recargar la página (el estado es por sesión).
- Pregunta fuera del guion: `docs/DEFENSA_ORAL.md`.
