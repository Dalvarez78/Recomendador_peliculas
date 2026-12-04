"""Filtrado basado en contenido con embeddings NLP (Sentence-Transformers) y similitud coseno."""

import functools
import pickle
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

NOMBRE_MODELO_NLP = "all-MiniLM-L6-v2"
RUTA_EMBEDDINGS = Path(__file__).resolve().parent.parent / "data" / "content_embeddings.pkl"


@functools.lru_cache(maxsize=1)
def _cargar_modelo_nlp():
    """Carga el modelo SentenceTransformer solo una vez si está disponible."""
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(NOMBRE_MODELO_NLP)
    except Exception:
        return None


def _normalizar_filas(matriz: np.ndarray) -> np.ndarray:
    """Normaliza cada vector fila a norma L2 unitaria para usar producto escalar como coseno."""
    normas = np.linalg.norm(matriz, axis=1, keepdims=True)
    normas = np.maximum(normas, 1e-10)
    return (matriz / normas).astype(np.float32)


class FiltroContenido:
    """Recomienda películas midiendo su cercanía semántica en un espacio de embeddings."""

    def __init__(self):
        self.embeddings = None
        self.movie_ids = None
        self.indice_por_id = {}

    def _verificar_cargado(self):
        if self.embeddings is None or self.movie_ids is None:
            raise RuntimeError("Los embeddings no están cargados. Llama antes a construir_embeddings().")

    def construir_embeddings(self, peliculas_df, forzar: bool = False):
        """Carga los embeddings desde disco o los genera con all-MiniLM-L6-v2."""
        if not forzar and RUTA_EMBEDDINGS.exists():
            try:
                with open(RUTA_EMBEDDINGS, "rb") as archivo:
                    datos = pickle.load(archivo)
                self.embeddings = _normalizar_filas(datos["embeddings"])
                self.movie_ids = [int(mid) for mid in datos["movie_ids"]]
                self.indice_por_id = {mid: i for i, mid in enumerate(self.movie_ids)}
                if len(self.movie_ids) == len(peliculas_df):
                    return self
            except Exception:
                pass

        columna_texto = "texto_combinado" if "texto_combinado" in peliculas_df.columns else "combined_text"
        textos = peliculas_df[columna_texto].fillna("").tolist()
        ids = [int(mid) for mid in peliculas_df["movie_id"].tolist()]

        modelo = _cargar_modelo_nlp()
        if modelo is not None:
            vectores = modelo.encode(
                textos,
                convert_to_numpy=True,
                show_progress_bar=False,
                batch_size=64,
            )
            self.embeddings = _normalizar_filas(vectores)
        else:
            # Respaldo offline ligero con TF-IDF por si no hay conexión o falla HuggingFace
            vectorizador = TfidfVectorizer(max_features=384, stop_words="english")
            matriz_tfidf = vectorizador.fit_transform(textos).toarray()
            self.embeddings = _normalizar_filas(matriz_tfidf)

        self.movie_ids = ids
        self.indice_por_id = {mid: i for i, mid in enumerate(self.movie_ids)}

        RUTA_EMBEDDINGS.parent.mkdir(parents=True, exist_ok=True)
        with open(RUTA_EMBEDDINGS, "wb") as archivo:
            pickle.dump(
                {"embeddings": self.embeddings, "movie_ids": self.movie_ids},
                archivo,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        return self

    def similitud_entre(self, origen_id: int, destino_id: int) -> float:
        """Devuelve la similitud del coseno [0, 1] entre dos películas."""
        self._verificar_cargado()
        i = self.indice_por_id.get(int(origen_id))
        j = self.indice_por_id.get(int(destino_id))
        if i is None or j is None:
            return 0.0
        sim = float(np.dot(self.embeddings[i], self.embeddings[j]))
        return max(0.0, min(1.0, sim))

    def recomendar_similares(self, movie_id: int, n: int = 10, excluir_ids=None):
        """Devuelve las n películas más parecidas a una película dada."""
        self._verificar_cargado()
        idx = self.indice_por_id.get(int(movie_id))
        if idx is None:
            return []

        excluir = set(int(m) for m in (excluir_ids or [])) | {int(movie_id)}
        similitudes = self.embeddings @ self.embeddings[idx]
        orden = np.argsort(similitudes)[::-1]

        resultados = []
        for i in orden:
            mid = self.movie_ids[i]
            if mid not in excluir:
                resultados.append((mid, float(max(0.0, similitudes[i]))))
                if len(resultados) >= n:
                    break
        return resultados

    def construir_perfil_usuario(self, peliculas_gustadas, pesos=None) -> np.ndarray | None:
        """Construye un vector de gusto promediando los embeddings de películas bien valoradas."""
        self._verificar_cargado()
        indices = []
        pesos_validos = []

        for pos, mid in enumerate(peliculas_gustadas):
            idx = self.indice_por_id.get(int(mid))
            if idx is not None:
                indices.append(idx)
                pesos_validos.append(float(pesos[pos]) if pesos is not None else 1.0)

        if not indices:
            return None

        pesos_arr = np.array(pesos_validos, dtype=np.float32).reshape(-1, 1)
        perfil = np.sum(self.embeddings[indices] * pesos_arr, axis=0, keepdims=True)
        return _normalizar_filas(perfil)[0]

    def recomendar_por_historial(self, peliculas_gustadas, pesos=None, n: int = 10, excluir_ids=None):
        """Recomienda películas cercanas al vector promedio del historial del usuario."""
        perfil = self.construir_perfil_usuario(peliculas_gustadas, pesos=pesos)
        if perfil is None:
            return []

        excluir = set(int(m) for m in (excluir_ids or [])) | set(int(m) for m in peliculas_gustadas)
        similitudes = self.embeddings @ perfil
        orden = np.argsort(similitudes)[::-1]

        resultados = []
        for i in orden:
            mid = self.movie_ids[i]
            if mid not in excluir:
                resultados.append((mid, float(max(0.0, similitudes[i]))))
                if len(resultados) >= n:
                    break
        return resultados

    def puntuaciones_para_candidatos(self, peliculas_gustadas, candidatos_ids, pesos=None) -> dict[int, float]:
        """Calcula la similitud real del perfil del usuario frente a una lista concreta de películas."""
        perfil = self.construir_perfil_usuario(peliculas_gustadas, pesos=pesos)
        if perfil is None:
            return {int(mid): 0.0 for mid in candidatos_ids}

        scores = {}
        for mid in candidatos_ids:
            idx = self.indice_por_id.get(int(mid))
            if idx is None:
                scores[int(mid)] = 0.0
            else:
                sim = float(np.dot(self.embeddings[idx], perfil))
                scores[int(mid)] = max(0.0, min(1.0, sim))
        return scores

    def pelicula_mas_cercana_del_historial(self, candidato_id: int, peliculas_gustadas) -> tuple[int | None, float]:
        """Encuentra cuál de las películas gustadas se parece más a la recomendación."""
        self._verificar_cargado()
        idx_cand = self.indice_por_id.get(int(candidato_id))
        if idx_cand is None:
            return None, 0.0

        mejor_id = None
        mejor_sim = -1.0
        vec_cand = self.embeddings[idx_cand]
        for mid in peliculas_gustadas:
            idx_g = self.indice_por_id.get(int(mid))
            if idx_g is None:
                continue
            sim = float(np.dot(vec_cand, self.embeddings[idx_g]))
            if sim > mejor_sim:
                mejor_sim = sim
                mejor_id = int(mid)
        return mejor_id, max(0.0, mejor_sim)

    def recomendar_por_generos(
        self,
        generos_elegidos: list[str],
        peliculas_df,
        valoraciones_df=None,
        n: int = 10,
    ):
        """Modo Cold Start: arma un perfil vectorial sintético a partir de los géneros elegidos."""
        self._verificar_cargado()
        if not generos_elegidos:
            return []

        objetivo = {g.lower() for g in generos_elegidos}

        # Calculamos popularidad media para dar más peso a películas representativas como semilla
        if valoraciones_df is not None and not valoraciones_df.empty:
            resumen = valoraciones_df.groupby("movie_id")["rating"].agg(["count", "mean"])
            # Media bayesiana sencilla para evitar sesgo hacia películas con 1 solo voto
            c_min = 20.0
            media_global = float(valoraciones_df["rating"].mean())
            resumen["calidad"] = (
                (resumen["count"] * resumen["mean"] + c_min * media_global)
                / (resumen["count"] + c_min)
            )
            mapa_calidad = resumen["calidad"].to_dict()
        else:
            mapa_calidad = {}

        coincidencias_por_id = {}
        semillas = []
        pesos_semillas = []

        col_generos = "generos" if "generos" in peliculas_df.columns else "genres"
        for _, fila in peliculas_df.iterrows():
            mid = int(fila["movie_id"])
            gs = fila[col_generos]
            lista_g = gs if isinstance(gs, list) else [x.strip() for x in str(gs).split("|") if x.strip()]
            n_match = len(objetivo.intersection({g.lower() for g in lista_g}))
            coincidencias_por_id[mid] = n_match / len(objetivo)
            if n_match > 0:
                calidad = float(mapa_calidad.get(mid, 3.0))
                # Priorizamos películas que cumplan varios géneros elegidos y tengan buena valoración
                semillas.append((mid, n_match, calidad))

        if not semillas:
            return []

        semillas.sort(key=lambda x: (x[1], x[2]), reverse=True)
        top_semillas = semillas[:30]

        indices_semilla = []
        for mid, n_match, calidad in top_semillas:
            idx = self.indice_por_id.get(mid)
            if idx is not None:
                indices_semilla.append(idx)
                pesos_semillas.append(n_match * calidad)

        if not indices_semilla:
            return []

        pesos_arr = np.array(pesos_semillas, dtype=np.float32).reshape(-1, 1)
        perfil_sintetico = _normalizar_filas(
            np.sum(self.embeddings[indices_semilla] * pesos_arr, axis=0, keepdims=True)
        )[0]

        similitudes = self.embeddings @ perfil_sintetico

        resultados = []
        for i, sim in enumerate(similitudes):
            mid = self.movie_ids[i]
            ratio_generos = coincidencias_por_id.get(mid, 0.0)
            if ratio_generos == 0.0:
                continue
            calidad_norm = (float(mapa_calidad.get(mid, 3.2)) - 1.0) / 4.0
            score_final = 0.55 * max(0.0, float(sim)) + 0.30 * ratio_generos + 0.15 * calidad_norm
            resultados.append((mid, min(0.99, float(score_final))))

        resultados.sort(key=lambda x: x[1], reverse=True)
        return resultados[:n]


# Alias por compatibilidad
ContentBasedFilter = FiltroContenido
