"""Interfaz web en Streamlit para el recomendador híbrido de películas."""

import html
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.collaborative import FiltroColaborativo
from src.content_based import FiltroContenido
from src.data_loader import cargar_datos
from src.hybrid_engine import MotorHibrido

st.set_page_config(
    page_title="CineMatch | Recomendador Híbrido de Películas",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Traducción de géneros de MovieLens para mostrarlos en español sin perder el filtro original
GENEROS_ES = {
    "Action": "Acción",
    "Adventure": "Aventura",
    "Animation": "Animación",
    "Children's": "Infantil",
    "Comedy": "Comedia",
    "Crime": "Crimen",
    "Documentary": "Documental",
    "Drama": "Drama",
    "Fantasy": "Fantasía",
    "Film-Noir": "Cine Negro",
    "Horror": "Terror",
    "Musical": "Musical",
    "Mystery": "Misterio",
    "Romance": "Romance",
    "Sci-Fi": "Ciencia Ficción",
    "Thriller": "Suspense",
    "War": "Bélico",
    "Western": "Western",
}

COLORES_GENERO = {
    "Sci-Fi": ("#0f2027", "#203a43", "#00b4d8"),
    "Action": ("#2b090c", "#540b0e", "#e50914"),
    "Thriller": ("#1b1b2f", "#2c2c54", "#e43f5a"),
    "Horror": ("#1a0000", "#3d0000", "#d90429"),
    "Drama": ("#141e30", "#243b55", "#f4a261"),
    "Comedy": ("#2d1e2f", "#4a2545", "#ffb703"),
    "Romance": ("#2c071b", "#590d22", "#ff4d6d"),
    "Animation": ("#132a13", "#31572c", "#90be6d"),
    "Adventure": ("#1b263b", "#415a77", "#fca311"),
    "Crime": ("#161a1d", "#2b2d42", "#ef233c"),
}

PERFILES_EJEMPLO = {
    "Fan de Ciencia Ficción (#843)": 843,
    "Amante del Terror y Suspense (#367)": 367,
    "Clásicos y Comedia (#1)": 1,
    "Aventuras y Animación (#885)": 885,
    "Elegir otro usuario manualmente...": None,
}

ESTILOS_CSS = """
<style>
    .stApp {
        background-color: #141414;
        color: #ffffff;
    }
    section[data-testid="stSidebar"] {
        background-color: #191919;
        border-right: 1px solid #2b2b2b;
    }
    .titulo-logo {
        font-size: 1.9rem;
        font-weight: 800;
        color: #E50914;
        letter-spacing: -0.5px;
        margin-bottom: 0;
    }
    .subtitulo-logo {
        font-size: 0.8rem;
        color: #9e9e9e;
        margin-bottom: 1rem;
    }
    .kpi-caja {
        background-color: #1f1f1f;
        border: 1px solid #2d2d2d;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.6rem;
    }
    .kpi-titulo {
        font-size: 0.72rem;
        color: #9a9a9a;
        text-transform: uppercase;
        letter-spacing: 0.7px;
    }
    .kpi-valor {
        font-size: 1.25rem;
        font-weight: 700;
        color: #ffffff;
    }
    .tarjeta-peli {
        background-color: #1d1d1d;
        border: 1px solid #2c2c2c;
        border-radius: 12px;
        overflow: hidden;
        margin-bottom: 1rem;
        transition: transform 0.18s ease, border-color 0.18s ease;
    }
    .tarjeta-peli:hover {
        transform: translateY(-3px);
        border-color: #E50914;
    }
    .poster-cabecera {
        position: relative;
        height: 170px;
        padding: 1rem;
        display: flex;
        flex-direction: column;
        justify-content: flex-end;
        overflow: hidden;
    }
    .poster-img {
        width: 100%;
        height: 170px;
        object-fit: cover;
        display: block;
    }
    .badge-rank {
        position: absolute;
        top: 10px;
        left: 10px;
        background: rgba(0, 0, 0, 0.78);
        color: #ffffff;
        font-weight: 700;
        font-size: 0.85rem;
        padding: 3px 10px;
        border-radius: 20px;
        border: 1px solid #3f3f3f;
    }
    .badge-match {
        position: absolute;
        top: 10px;
        right: 10px;
        background: #E50914;
        color: #ffffff;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 4px 11px;
        border-radius: 20px;
    }
    .poster-titulo {
        font-size: 1.12rem;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.25;
        text-shadow: 0 2px 6px rgba(0, 0, 0, 0.8);
    }
    .poster-anio {
        font-size: 0.82rem;
        color: #dcdcdc;
        margin-top: 2px;
    }
    .cuerpo-peli {
        padding: 0.9rem 1rem 1rem 1rem;
    }
    .badge-genero {
        display: inline-block;
        padding: 2px 9px;
        margin: 2px 4px 2px 0;
        border-radius: 14px;
        font-size: 0.72rem;
        font-weight: 600;
        background-color: #292929;
        color: #e0e0e0;
        border: 1px solid #3a3a3a;
    }
    .badge-genero-activo {
        background-color: rgba(229, 9, 20, 0.16);
        color: #ff6b6b;
        border-color: #E50914;
    }
    .motivo-box {
        margin-top: 0.65rem;
        padding: 0.55rem 0.75rem;
        background-color: #151515;
        border-left: 3px solid #E50914;
        border-radius: 6px;
        font-size: 0.83rem;
        color: #cfcfcf;
    }
    .reparto-txt {
        margin-top: 0.45rem;
        font-size: 0.76rem;
        color: #8f8f8f;
    }
    .fila-historial {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 5px 0;
        border-bottom: 1px solid #282828;
        font-size: 0.84rem;
    }
    .nota-estrella {
        color: #f5c518;
        font-weight: 700;
        margin-left: 8px;
        white-space: nowrap;
    }
</style>
"""


@st.cache_data(show_spinner=False)
def obtener_datos():
    return cargar_datos()


@st.cache_resource(show_spinner=False)
def inicializar_motor(_peliculas_df, _valoraciones_df):
    cf = FiltroColaborativo(n_factores=50)
    cf.entrenar(_valoraciones_df)

    cb = FiltroContenido()
    cb.construir_embeddings(_peliculas_df)

    motor = MotorHibrido(cf, cb, _peliculas_df, _valoraciones_df)
    return cf, cb, motor


def _traducir_genero(genero: str) -> str:
    return GENEROS_ES.get(genero, genero)


def _renderizar_tarjeta(puesto: int, item: dict):
    titulo = html.escape(str(item.get("titulo", "")))
    anio = item.get("anio")
    anio_txt = str(int(anio)) if pd.notna(anio) and anio else "s/f"
    generos = item.get("generos", [])
    reparto = html.escape(str(item.get("reparto", "")))
    explicacion = html.escape(str(item.get("explicacion", "")))
    score = float(item.get("score_hibrido", 0.0))
    match_pct = max(1, min(99, int(round(score * 100))))
    poster_url = str(item.get("poster_url", "")).strip()

    primer_genero = generos[0] if generos else "Drama"
    c1, c2, acento = COLORES_GENERO.get(primer_genero, ("#181824", "#282838", "#E50914"))

    badges_html = "".join(
        f'<span class="badge-genero">{html.escape(_traducir_genero(g))}</span>'
        for g in generos[:4]
    )

    if poster_url.startswith("http"):
        cabecera_html = (
            f'<div class="poster-cabecera" style="padding:0; background:linear-gradient(135deg,{c1},{c2});">'
            f'<img class="poster-img" src="{html.escape(poster_url)}" alt="{titulo}">'
            f'<div class="badge-rank">#{puesto}</div>'
            f'<div class="badge-match">{match_pct}% afinidad</div>'
            f'</div>'
        )
    else:
        cabecera_html = (
            f'<div class="poster-cabecera" style="background:radial-gradient(circle at top right, {acento}33, transparent 55%), linear-gradient(135deg, {c1}, {c2}); border-bottom:2px solid {acento}66;">'
            f'<div class="badge-rank">#{puesto}</div>'
            f'<div class="badge-match">{match_pct}% afinidad</div>'
            f'<div class="poster-titulo">{titulo}</div>'
            f'<div class="poster-anio">{anio_txt} · {html.escape(_traducir_genero(primer_genero))}</div>'
            f'</div>'
        )

    reparto_html = f'<div class="reparto-txt">Reparto: {reparto}</div>' if reparto else ""

    st.markdown(
        f"""
        <div class="tarjeta-peli">
            {cabecera_html}
            <div class="cuerpo-peli">
                <div>{badges_html}</div>
                {reparto_html}
                <div class="motivo-box">{explicacion}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _dibujar_grafico_tecnico(recomendaciones: list[dict]) -> go.Figure:
    titulos = [
        (r["titulo"][:24] + "...") if len(r["titulo"]) > 24 else r["titulo"]
        for r in recomendaciones
    ]
    scores_cf = [r.get("score_cf", 0.0) for r in recomendaciones]
    scores_cb = [r.get("score_cb", 0.0) for r in recomendaciones]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Colaborativo (SVD)",
        x=titulos,
        y=scores_cf,
        marker_color="#E50914",
    ))
    fig.add_trace(go.Bar(
        name="Contenido NLP (Embeddings)",
        x=titulos,
        y=scores_cb,
        marker_color="#3b82f6",
    ))
    fig.update_layout(
        barmode="group",
        plot_bgcolor="#191919",
        paper_bgcolor="#191919",
        font=dict(color="#d4d4d4", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(gridcolor="#2a2a2a", tickangle=-25),
        yaxis=dict(gridcolor="#2a2a2a", title="Puntuación normalizada (0 a 1)", range=[0, 1.05]),
        margin=dict(t=40, b=90, l=45, r=20),
        height=360,
    )
    return fig


def main():
    st.markdown(ESTILOS_CSS, unsafe_allow_html=True)

    with st.spinner("Cargando catálogo y modelos de recomendación..."):
        peliculas_df, valoraciones_df = obtener_datos()
        cf, cb, motor = inicializar_motor(peliculas_df, valoraciones_df)

    # Barra lateral
    with st.sidebar:
        st.markdown('<div class="titulo-logo">🎬 CineMatch</div>', unsafe_allow_html=True)
        st.markdown('<div class="subtitulo-logo">Motor de Recomendación Híbrido</div>', unsafe_allow_html=True)

        modo = st.radio(
            "Modo de demostración",
            ["👤 Usuario registrado (con historial)", "🆕 Usuario nuevo (Cold Start)"],
        )
        st.divider()

        if modo.startswith("👤"):
            perfil_elegido = st.selectbox(
                "Perfiles rápidos de prueba",
                options=list(PERFILES_EJEMPLO.keys()),
            )
            id_preset = PERFILES_EJEMPLO[perfil_elegido]
            if id_preset is not None:
                user_id = id_preset
            else:
                ids_validos = sorted(valoraciones_df["user_id"].unique().tolist())
                user_id = st.number_input(
                    "ID de usuario (1 - 943)",
                    min_value=int(min(ids_validos)),
                    max_value=int(max(ids_validos)),
                    value=1,
                    step=1,
                )

            alpha = st.slider(
                "Balance del motor híbrido (α)",
                min_value=0.0,
                max_value=1.0,
                value=0.60,
                step=0.05,
                help="α = 1 usa solo Filtrado Colaborativo; α = 0 usa solo similitud NLP por contenido.",
            )
            st.caption(f"Peso actual: **{int(alpha * 100)}% Colaborativo** · **{int((1 - alpha) * 100)}% Contenido NLP**")

            stats = motor.obtener_estadisticas_usuario(int(user_id))
            st.divider()
            col_a, col_b = st.columns(2)
            col_a.markdown(
                f'<div class="kpi-caja"><div class="kpi-titulo">Valoraciones</div>'
                f'<div class="kpi-valor">{stats["n_valoraciones"]}</div></div>',
                unsafe_allow_html=True,
            )
            col_b.markdown(
                f'<div class="kpi-caja"><div class="kpi-titulo">Nota media</div>'
                f'<div class="kpi-valor">★ {stats["media_valoraciones"]}</div></div>',
                unsafe_allow_html=True,
            )

            generos_html = "".join(
                f'<span class="badge-genero badge-genero-activo">{html.escape(_traducir_genero(g))}</span>'
                for g in stats["generos_favoritos"]
            )
            st.markdown(f"<div style='margin-bottom:0.8rem'>{generos_html}</div>", unsafe_allow_html=True)

            st.markdown("**Películas mejor valoradas en su historial**")
            for fav in stats["historial"]:
                titulo_corto = html.escape(fav["titulo"])
                st.markdown(
                    f'<div class="fila-historial">'
                    f'<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">{titulo_corto}</span>'
                    f'<span class="nota-estrella">★ {int(fav["rating"])}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            generos_cold_start = []
        else:
            user_id = None
            alpha = 0.0
            st.info(
                "Cuando entra un usuario sin historial no podemos usar filtrado colaborativo. "
                "Eligiendo 3 géneros construimos un perfil vectorial sintético al instante para empezar a recomendar."
            )
            opciones_es = {GENEROS_ES[g]: g for g in sorted(GENEROS_ES)}
            seleccion_es = st.multiselect(
                "Elige tus géneros favoritos (recomendado: 3)",
                options=list(opciones_es.keys()),
                default=["Ciencia Ficción", "Acción", "Suspense"],
                max_selections=5,
            )
            generos_cold_start = [opciones_es[nombre] for nombre in seleccion_es]

        st.divider()
        st.caption(
            "Proyecto de portfolio desarrollado por **David Álvarez** · "
            "[Código en GitHub](https://github.com/Dalvarez78/Recomendador_peliculas)"
        )

    # Cabecera principal enfocada a entender el proyecto en segundos
    st.title("🎬 CineMatch: Recomendador Híbrido de Películas")
    st.markdown(
        "Sistema que combina **Filtrado Colaborativo (SVD)** y **Procesamiento de Lenguaje Natural (Embeddings)** "
        "sobre MovieLens 100k, resolviendo el arranque en frío (*Cold Start*) para usuarios nuevos en tiempo real."
    )

    rmse_val = cf.obtener_rmse()
    mae_val = cf.metricas.get("mae_test")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Películas en catálogo", f"{peliculas_df['movie_id'].nunique():,}")
    k2.metric("Valoraciones reales", f"{len(valoraciones_df):,}")
    k3.metric("Usuarios analizados", f"{valoraciones_df['user_id'].nunique():,}")
    k4.metric(
        "Error SVD (RMSE Test 80/20)",
        f"{rmse_val:.3f} ★" if pd.notna(rmse_val) else "N/A",
        delta=f"MAE: {mae_val:.3f} ★" if mae_val else None,
        delta_color="off",
    )

    st.divider()

    # Generación automática de recomendaciones según el modo elegido
    if modo.startswith("👤"):
        st.subheader(f"Top 10 recomendaciones para el Usuario #{int(user_id)}")
        recomendaciones = motor.recomendar_usuario(int(user_id), n=10, alpha=alpha)
    else:
        if len(generos_cold_start) < 2:
            st.warning("Selecciona al menos 2 géneros en la barra lateral para construir tu perfil inicial.")
            return
        etiquetas_es = ", ".join(_traducir_genero(g) for g in generos_cold_start)
        st.subheader(f"Recomendaciones iniciales (Cold Start): {etiquetas_es}")
        recomendaciones = motor.recomendar_cold_start(generos_cold_start, n=10)

    if not recomendaciones:
        st.warning("No se encontraron recomendaciones con los filtros actuales.")
        return

    # Cuadrícula de tarjetas (2 columnas)
    for inicio in range(0, len(recomendaciones), 2):
        cols = st.columns(2)
        for offset, col in enumerate(cols):
            idx = inicio + offset
            if idx < len(recomendaciones):
                with col:
                    _renderizar_tarjeta(idx + 1, recomendaciones[idx])

    # Panel técnico desplegable para perfiles técnicos / reclutadores
    with st.expander("🔍 Detalles técnicos y desglose de puntuaciones", expanded=False):
        col_graf, col_texto = st.columns([3, 2])
        with col_graf:
            st.plotly_chart(_dibujar_grafico_tecnico(recomendaciones), use_container_width=True)
        with col_texto:
            st.markdown(
                f"""
                **¿Cómo calcula el motor cada puntuación?**

                1. **Filtrado Colaborativo (`scipy.sparse.linalg.svds`)**:
                   Factoriza la matriz usuario-película de {len(valoraciones_df):,} valoraciones usando 50 factores latentes y centrado por usuario.
                2. **Filtrado por Contenido (`all-MiniLM-L6-v2`)**:
                   Convierte título, géneros, sinopsis y reparto en vectores de 384 dimensiones para medir similitud semántica por coseno.
                3. **Fusión Híbrida**:
                   `Score = α · CF + (1 − α) · NLP` (valor actual `α = {alpha:.2f}`).
                4. **Cold Start**:
                   Sin historial previo, crea un vector promedio ponderado con las películas más representativas de los géneros elegidos.
                """
            )

        tabla_debug = pd.DataFrame([
            {
                "Película": r["titulo"],
                "Año": int(r["anio"]) if pd.notna(r.get("anio")) and r.get("anio") else "",
                "Score Híbrido": r["score_hibrido"],
                "Score CF": r["score_cf"],
                "Score NLP": r["score_cb"],
                "Motivo": r["explicacion"],
            }
            for r in recomendaciones
        ])
        st.dataframe(tabla_debug, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
