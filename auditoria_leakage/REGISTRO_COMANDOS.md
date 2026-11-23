# Registro de comandos y resultados

Ejecutados el 16 de noviembre de 2026 desde la raíz del proyecto, con `.venv/bin/python` (Python 3.12.4) y
`PYTHONDONTWRITEBYTECODE=1`. Apple M1, 8 GB. Los scripts se ejecutan también desde `auditoria_leakage/scripts/`.

| # | Comando | Resultado | Tiempo aprox. | Salida |
|---|---|---|---|---|
| 1 | `python auditoria_leakage/scripts/00_hashes.py antes` | 132 archivos registrados | segundos | `evidencia/hashes_antes.json` |
| 2 | `python auditoria_leakage/scripts/01_particiones_y_coincidencias.py` | 25 de 25 comprobaciones | < 1 min | `evidencia/01_…json` |
| 3 | `python auditoria_leakage/scripts/02_modelos_congelados.py` | 116 de 116 (tras dos correcciones del script, abajo) | ~5 min | `evidencia/02_…json` |
| 4 | `python -m pytest auditoria_leakage/tests -q -p no:cacheprovider` | 18 pasan | 7 s | — |
| 5 | `python auditoria_leakage/scripts/03_test_guardado_y_casi_duplicados.py` | 4 de 4 (primera ejecución: 3 de 4, abajo) | < 1 min | `evidencia/03_…json` |
| 6 | `python auditoria_leakage/scripts/04_control_etiquetas_permutadas.py` | 5 de 5 | 25 s | `evidencia/04_…json` |
| 7 | `python auditoria_leakage/scripts/05_cronologia.py` | 4 de 4 | segundos | `evidencia/05_…json` |
| 8 | `python auditoria_leakage/scripts/06_mlp_early_stopping_exploratorio.py` | exploratorio, sin veredicto | < 1 min | `evidencia/06_…json` |
| 9 | `python -m pytest tests -q -p no:cacheprovider` | 42 pasan (pruebas del proyecto) | 4 s | — |
| 10 | `python auditoria_leakage/scripts/00_hashes.py despues` | 0 modificados, 0 eliminados, 0 nuevos | segundos | `evidencia/comparacion_hashes.txt` |

## Incidencias durante la auditoría

- **Script 02, dos fallos del propio script** antes de completarse: buscaba `feature_names_in_` en el primer paso
  del pipeline. `CategoryCaster` (HistGB) no lo registra, y LightGBM tampoco lo expone en el estimador. Se corrigió
  la consulta; de ahí sale la nota sobre el esquema de HistGB en el informe.
- **Script 03, una comprobación falló en la primera ejecución:** «exacto ⊂ N2 ⊂ N1». Redondear a una cifra no es un
  engrosamiento exacto de redondear a dos (2 filas). Se cambió N1 por N1 ∪ N2 y se dejó escrito en el script. Las
  cifras del corte N1 cambiaron de 65,192 a 65,190 filas; las métricas, en la cuarta cifra decimal.
- Las pruebas pasaron a la primera; por eso se añadió un control positivo que demuestra que la comprobación de
  duplicados sí falla con una partición no agrupada.

## Cómputo que sí se ejecutó (y por qué no es reentrenamiento del proyecto)

- Un reajuste en memoria de Gradient Boosting, árbol, Naive Bayes y Dummy con desarrollo, y uno del árbol con
  training completo como control (script 02). Se descartan al terminar.
- Validación cruzada de cuatro configuraciones baratas con los folds guardados (script 02).
- Validación cruzada sobre muestras de 20,000 y 30,000 filas de desarrollo (scripts 04 y 06).
- Búsqueda, congelación y evaluación del código del proyecto sobre **datos sintéticos en directorios temporales**
  (pruebas del sandbox). No tocan `artifacts/` ni `results/`.

Nada de lo anterior usa test para decidir, y nada se guardó como resultado del proyecto.

## Consultas externas

- Página oficial de UNSW-NB15 (texto sobre generación, partición y condiciones de uso).
- Una búsqueda web del artículo de 2015: no devolvió el texto del artículo.
