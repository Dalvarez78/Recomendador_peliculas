# 🎬 CineMatch — Recomendador Híbrido de Películas

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App%20Interactiva-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/Scikit--Learn-Similitud%20y%20NLP-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Sentence Transformers](https://img.shields.io/badge/NLP-all--MiniLM--L6--v2-2EA44F?logo=huggingface&logoColor=white)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-green.svg)](LICENSE)

> **¿Qué he hecho en este proyecto?** He montado un motor de recomendación de películas en Python que combina **Filtrado Colaborativo (SVD)** con **Embeddings de texto (NLP)** sobre 100.000 valoraciones reales, e incluye una solución en tiempo real para usuarios nuevos sin historial (*Cold Start*), todo publicado en una interfaz web con Streamlit.

---

## 🎯 El problema que resuelve

En plataformas como Netflix o Prime Video hay dos retos muy conocidos cuando quieres recomendar algo útil:

1. **Si un usuario ya tiene historial:** puedes aprender de sus gustos y compararlos con otros usuarios parecidos, pero si solo usas valoraciones pasadas acabas recomendando siempre lo más popular.
2. **Si el usuario es nuevo (*Cold Start*):** acaba de entrar en la app y todavía no ha valorado ninguna película. Un modelo basado únicamente en historial no tiene datos con los que trabajar.

Para resolver ambos casos, he planteado **CineMatch** con un enfoque híbrido:

- **Con usuarios registrados:** he combinado las predicciones del filtrado colaborativo (qué valoran usuarios con gustos parecidos) con la cercanía semántica del contenido (sinopsis, géneros y reparto de sus películas favoritas). También he añadido un control en la interfaz para mover el peso $\alpha$ en vivo y ver cómo cambia el ranking.
- **Con usuarios nuevos (*Cold Start*):** he hecho que el usuario elija 3 géneros iniciales y que el sistema construya un **perfil vectorial sintético** promediando los embeddings de las películas más representativas de esos géneros para devolver recomendaciones útiles desde el primer segundo.
- **Explicabilidad:** debajo de cada película he incluido el motivo concreto por el que el motor la ha elegido (por similitud con una película concreta de su historial o por afinidad colaborativa).

---

## 🏗️ Arquitectura del sistema

```mermaid
flowchart LR
    A[Usuario] -->|Tiene historial| B[Filtrado Colaborativo - SVD]
    A -->|Tiene historial| C[Embeddings NLP - MiniLM]
    A -->|Usuario nuevo / Cold Start| D[Perfil Sintético por Géneros]
    B --> E[Motor Híbrido: α·CF + 1-α·NLP]
    C --> E
    D --> F[Similitud Coseno + Calidad]
    E --> G[Top 10 Películas + Explicación en Streamlit]
    F --> G
```

| Módulo | Archivo | Qué hace |
|---|---|---|
| **Carga de datos** | `src/data_loader.py` | Descarga MovieLens 100k, limpia títulos y añade sinopsis y reparto a 44 películas clave (con soporte opcional para API de TMDB). |
| **Filtrado Colaborativo** | `src/collaborative.py` | Factoriza la matriz dispersa usuario × película con `scipy.sparse.linalg.svds` (15 factores latentes) y evalúa el error real en holdout 80/20. |
| **Filtrado por Contenido** | `src/content_based.py` | Genera vectores de 384 dimensiones con `all-MiniLM-L6-v2` combinando título, géneros, sinopsis y reparto, y resuelve el Cold Start. |
| **Motor Híbrido** | `src/hybrid_engine.py` | Normaliza los candidatos de ambos modelos, aplica el peso $\alpha$ y redacta la explicación personalizada para cada tarjeta. |
| **Interfaz Web** | `app.py` | App interactiva en Streamlit con perfiles de prueba, slider para $\alpha$, simulador Cold Start y gráfico comparativo en Plotly. |

---

## 🧠 Qué he hecho a nivel técnico (y por qué)

- **He usado `scipy.sparse.linalg.svds` en vez de `scikit-surprise`:** `scikit-surprise` requiere compilar extensiones en C++ y suele dar fallos al desplegar en Streamlit Community Cloud. Usando matrices dispersas de `scipy` tengo control directo sobre el centrado por usuario, evito problemas de compilación y he podido almacenar solo las matrices factorizadas (`U`, `Σ`, `Vᵀ`, ~550 KB) en vez de guardar una matriz densa de varios megas.
- **He elegido `n_factores = 15` tras validar con 80/20:** he probado valores entre 15 y 50 factores latentes. Con `k = 50` el error en entrenamiento bajaba a `0.7279`, pero empeoraba en datos no vistos (`RMSE = 1.0017`). Con `k = 15` la generalización mejora (`RMSE = 0.9845` y `MAE = 0.7795` en test), evitando sobreajuste sobre una matriz con más del 93% de celdas vacías.
- **He dejado los embeddings precalculados para Streamlit Cloud:** los archivos en `data/` (`movies_enriched.pkl`, `ratings.pkl`, `cf_model.pkl` y `content_embeddings.pkl`) ocupan unos **6,6 MB en total**. Al dejarlos listos en el repositorio, la app arranca en pocos segundos y consume muy poca RAM (muy por debajo del límite de 1 GB del plan gratuito de Streamlit Cloud), sin tener que re-entrenar ni descargar modelos pesados en cada reinicio.
- **He evitado pósters con enlaces rotos:** en lugar de depender de URLs externas que caducan o devuelven errores 404/429, he hecho que cada tarjeta genere una carátula minimalista por género (y si se configura una `TMDB_API_KEY` en variables de entorno o Streamlit Secrets, carga automáticamente el póster real de TMDB).

---

## 📊 Resultados que he medido sobre MovieLens 100k

Datos del conjunto [MovieLens 100k](https://grouplens.org/datasets/movielens/100k/) de GroupLens Research: **1.682 películas**, **943 usuarios** y **100.000 valoraciones** (escala 1–5 estrellas).

| Métrica | Resultado | Detalle de la medición |
|---|---|---|
| **RMSE (Test 20%)** | **0.9845 ★** | Error cuadrático medio sobre valoraciones no vistas (división 80/20). |
| **MAE (Test 20%)** | **0.7795 ★** | Error absoluto medio en la predicción de estrellas. |
| **HitRate@10** | **46.5%** | Porcentaje de usuarios (muestra de 150) con al menos un acierto real $\ge 4★$ en el Top 10. |
| **Precision@10** | **7.2%** | Proporción media de aciertos en el Top 10 sobre todo el catálogo de 1.682 películas (~10× mejor que una selección aleatoria). |
| **Tiempo de respuesta** | **< 80 ms** | Latencia por consulta tras cargar los modelos cacheados en memoria. |

---

## 📁 Estructura del proyecto

```text
Recomendador_peliculas/
│
├── .streamlit/
│   └── config.toml               # Tema oscuro de la aplicación
├── data/
│   ├── .gitkeep
│   ├── movies_enriched.pkl       # Catálogo limpio con sinopsis y reparto (~235 KB)
│   ├── ratings.pkl               # 100.000 valoraciones de MovieLens (~3.2 MB)
│   ├── cf_model.pkl              # Modelo SVD factorizado y métricas (~550 KB)
│   └── content_embeddings.pkl    # Embeddings 384-d precalculados (~2.6 MB)
├── src/
│   ├── __init__.py
│   ├── data_loader.py            # Descarga y preparación del dataset
│   ├── collaborative.py          # Filtrado colaborativo con SVD truncado
│   ├── content_based.py          # Embeddings con Sentence-Transformers y Cold Start
│   └── hybrid_engine.py          # Fusión ponderada y explicaciones
├── app.py                        # Interfaz principal en Streamlit
├── setup_data.py                 # Script opcional para regenerar datos y embeddings
├── requirements.txt              # Dependencias ligeras (PyTorch CPU)
├── LICENSE                       # Licencia MIT
└── README.md
```

---

## 🚀 Cómo ejecutarlo en local

### 1. Clonar el repositorio
```powershell
git clone https://github.com/Dalvarez78/Recomendador_peliculas.git
cd Recomendador_peliculas
```

### 2. Crear un entorno virtual e instalar dependencias
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1    # En Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Lanzar la aplicación
```powershell
streamlit run app.py
```

La aplicación se abrirá en `http://localhost:8501`.  
*(Opcional: si quieres volver a descargar MovieLens y recalcular los embeddings desde cero, ejecuta antes `python setup_data.py`).*

---

## 🌐 Despliegue en Streamlit Community Cloud

El repositorio ya está preparado para publicarse gratis en [share.streamlit.io](https://share.streamlit.io/):

1. Inicia sesión en **Streamlit Community Cloud** con tu cuenta de GitHub.
2. Pulsa **Create app** y selecciona el repositorio `Dalvarez78/Recomendador_peliculas`.
3. Configura la rama `main` y el archivo principal `app.py`.
4. *(Opcional)* Si quieres usar pósters reales de TMDB, añade `TMDB_API_KEY = "tu_api_key"` en **Advanced settings > Secrets**.
5. Pulsa **Deploy**.

---

## 🔮 Qué añadiría si lo sigo ampliando

- **Validación temporal y A/B testing de $\alpha$:** ajustar automáticamente el peso entre filtrado colaborativo y contenido según cuántas películas haya valorado cada usuario.
- **Re-ranking por diversidad (MMR):** evitar que el Top 10 muestre demasiadas secuelas o títulos casi idénticos de una misma saga.
- **Feedback interactivo en la UI:** permitir que el usuario valore las recomendaciones en tiempo real y recalcular su perfil al instante.

---