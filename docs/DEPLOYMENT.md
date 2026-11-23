# Publicación manual (pasos para el usuario)

> **Estado: preparado localmente; subida a GitHub y despliegue pendientes a cargo del usuario.**
> Nada de lo que sigue se ha ejecutado. No hay scripts ni automatizaciones que publiquen por ti.

## 1. Probar en local antes de subir

```bash
python -m venv .venv
source .venv/bin/activate            # en Windows: .venv\Scripts\activate
pip install -r requirements.txt      # basta para la app y la revisión rápida
python proyecto_final.py --stage demo   # comprueba modelo, hash y datos de demo en un segundo
python -m streamlit run app.py
```

La app abre en <http://localhost:8501>. Este es también el **respaldo para la exposición**: funciona
sin internet una vez instaladas las dependencias.

## 2. Qué subir al repositorio

El `.gitignore` ya excluye lo que no debe subirse. La app necesita exactamente esto:

| Ruta | Para qué |
|---|---|
| `app.py`, `src/`, `requirements.txt`, `.streamlit/config.toml` | La aplicación y su tema |
| `artifacts/final/frozen.json`, `artifacts/final/champion.joblib` | Modelo congelado y su ficha |
| `data/demo/demo_records.csv`, `data/demo/demo_records.json` | Registros del monitor |
| `results/*.csv`, `results/*.json` (sin los `predictions_*.csv.gz`) | Tablas de «Comparar modelos» |
| `reports/reporte_tecnico.pdf`, `reports/figures/` | Reporte descargable |
| `proyecto_final.py`, `configs/`, `tests/`, `scripts/`, `docs/`, `README.md`, `requirements-full.txt`, `requirements-dev.txt` | Reproducibilidad |

**No subir:** `data/raw/` (los CSV crudos), `.venv/`, `revision/`, `artifacts/final/models/` (todos los modelos,
pesados), `entrega/*.zip`, `CLAUDE.md` si prefieres no publicarlo.

Antes de subir, revisa con `git status` que no aparezca ningún archivo inesperado.

## 3. Crear el repositorio y subir

1. En <https://github.com/new> crea un repositorio (público, para el plan gratuito de Streamlit).
2. En la carpeta del proyecto:

```bash
git init
git add .
git status                           # revisa la lista antes de confirmar
git commit -m "Sentinel: proyecto final de ML"
git branch -M main
git remote add origin https://github.com/TU_USUARIO/TU_REPOSITORIO.git
git push -u origin main
```

## 4. Desplegar en Streamlit Community Cloud

1. Entra en <https://share.streamlit.io> con tu cuenta de GitHub.
2. Pulsa **Create app** y luego **Yup, I have an app**.
3. Indica el repositorio, la rama `main` y el archivo principal **`app.py`**.
4. Opcional: elige el subdominio en **App URL**.
5. En **Advanced settings** selecciona **Python 3.12** (la versión con la que se probó).
6. Pulsa **Deploy**. La primera instalación tarda unos minutos; los registros aparecen a la derecha.

`requirements.txt` debe estar en la raíz del repositorio, como ya está. Contiene solo lo que la app
necesita; Streamlit Community Cloud no instala `requirements-full.txt`, y no hace falta.

Si en **Resumen** aparece «⚠️ No disponible», falta alguno de los archivos de la tabla del paso 2 o
no coincide su hash: súbelo de nuevo desde tu copia local. No hay que reentrenar.

## 5. Comprobar el enlace

- Abre las seis páginas. En **Resumen** debe decir «✅ Cargado».
- En **Monitor**, pulsa Iniciar y revisa que avanza.
- En **Analizar CSV**, descarga el CSV de ejemplo y súbelo.
- Si algo falla, lee los registros: lo habitual es una dependencia que no instaló o un archivo de la
  tabla anterior que no se subió.

## 6. Antes de la exposición

- Las apps gratuitas se duermen si no reciben visitas. **Abre el enlace unos minutos antes** para
  despertarla.
- Ten la versión local arrancada como respaldo.
- Los recursos del plan gratuito son limitados y no están garantizados; por eso la app solo carga un
  modelo pequeño y lee tablas ya calculadas.
