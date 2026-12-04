"""Motor híbrido que combina filtrado colaborativo, embeddings NLP y cold start."""

import numpy as np
import pandas as pd


class ErrorColdStart(Exception):
    """Se lanza cuando se piden recomendaciones colaborativas para un usuario sin historial."""


def _normalizar_minmax(puntuaciones: dict[int, float]) -> dict[int, float]:
    """Escala un diccionario de puntuaciones al rango [0, 1]."""
    if not puntuaciones:
        return {}
    valores = np.array(list(puntuaciones.values()), dtype=float)
    minimo, maximo = float(valores.min()), float(valores.max())
    if maximo - minimo < 1e-9:
        return {mid: 0.5 for mid in puntuaciones}
    return {
        mid: float((val - minimo) / (maximo - minimo))
        for mid, val in puntuaciones.items()
    }


class MotorHibrido:
    """Combina las predicciones del modelo SVD (CF) y de embeddings (CB)."""

    def __init__(self, filtro_cf, filtro_cb, peliculas_df: pd.DataFrame, valoraciones_df: pd.DataFrame):
        self.cf = filtro_cf
        self.cb = filtro_cb
        self.peliculas_df = peliculas_df
        self.valoraciones_df = valoraciones_df

        self._catalogo = {
            int(fila["movie_id"]): fila.to_dict()
            for _, fila in peliculas_df.iterrows()
        }

    def recomendar_usuario(self, user_id: int, n: int = 10, alpha: float = 0.6) -> list[dict]:
        """Genera recomendaciones combinando CF (peso alpha) y contenido NLP (1 - alpha)."""
        alpha = float(np.clip(alpha, 0.0, 1.0))
        valoraciones_u = self.valoraciones_df[self.valoraciones_df["user_id"] == user_id]
        if valoraciones_u.empty:
            raise ErrorColdStart(
                f"El usuario {user_id} no tiene historial previo. Usa el modo Cold Start."
            )

        vistas = set(valoraciones_u["movie_id"].astype(int).tolist())

        # Candidatos del filtrado colaborativo
        recs_cf, _ = self.cf.recomendar_usuario(user_id, n=60, vistas=vistas)
        ids_cf = [mid for mid, _ in recs_cf]

        # Tomamos las 5 películas mejor valoradas del usuario como referencia para NLP
        historial = self.cf.obtener_historial(user_id, self.valoraciones_df, n=5)
        gustadas_ids = historial["movie_id"].astype(int).tolist() if not historial.empty else []
        gustadas_pesos = historial["rating"].astype(float).tolist() if not historial.empty else []

        ids_cb = []
        if gustadas_ids:
            recs_cb = self.cb.recomendar_por_historial(
                gustadas_ids,
                pesos=gustadas_pesos,
                n=60,
                excluir_ids=vistas,
            )
            ids_cb = [mid for mid, _ in recs_cb]

        # Calculamos ambos scores reales sobre todo el conjunto combinado de candidatos
        candidatos = list(set(ids_cf) | set(ids_cb))
        if not candidatos:
            return []

        scores_cf_brutos = {
            mid: self.cf.predecir_puntuacion(user_id, mid)
            for mid in candidatos
        }
        scores_cb_brutos = (
            self.cb.puntuaciones_para_candidatos(gustadas_ids, candidatos, pesos=gustadas_pesos)
            if gustadas_ids
            else {mid: 0.0 for mid in candidatos}
        )

        cf_norm = _normalizar_minmax(scores_cf_brutos)
        cb_norm = _normalizar_minmax(scores_cb_brutos)

        combinados = []
        for mid in candidatos:
            s_cf = cf_norm[mid]
            s_cb = cb_norm[mid]
            s_hibrido = alpha * s_cf + (1.0 - alpha) * s_cb
            combinados.append((mid, s_hibrido, s_cf, s_cb))

        combinados.sort(key=lambda x: x[1], reverse=True)

        resultados = []
        for mid, s_hib, s_cf, s_cb in combinados[:n]:
            info = self._catalogo.get(mid)
            if not info:
                continue

            # Buscamos la película concreta del historial más parecida a esta recomendación
            ref_id, sim_ref = (
                self.cb.pelicula_mas_cercana_del_historial(mid, gustadas_ids)
                if gustadas_ids
                else (None, 0.0)
            )
            titulo_ref = self._catalogo.get(ref_id, {}).get("titulo") if ref_id else None
            nota_estimada = 1.0 + 4.0 * scores_cf_brutos[mid]

            explicacion = self._redactar_explicacion(
                s_cf, s_cb, alpha, nota_estimada, titulo_ref, sim_ref
            )

            resultados.append({
                "movie_id": mid,
                "titulo": info.get("titulo", ""),
                "anio": info.get("anio", ""),
                "generos": info.get("generos", []),
                "sinopsis": info.get("sinopsis", ""),
                "reparto": info.get("reparto", ""),
                "poster_url": info.get("poster_url", ""),
                "score_hibrido": round(s_hib, 4),
                "score_cf": round(s_cf, 4),
                "score_cb": round(s_cb, 4),
                "nota_estimada": round(nota_estimada, 2),
                "explicacion": explicacion,
            })

        return resultados

    def recomendar_cold_start(self, generos: list[str], n: int = 10) -> list[dict]:
        """Recomienda películas a un usuario nuevo a partir de sus géneros favoritos."""
        if not generos:
            return []

        recs_cb = self.cb.recomendar_por_generos(
            generos, self.peliculas_df, self.valoraciones_df, n=n
        )
        generos_txt = ", ".join(generos)

        resultados = []
        for mid, score in recs_cb:
            info = self._catalogo.get(int(mid))
            if not info:
                continue
            resultados.append({
                "movie_id": int(mid),
                "titulo": info.get("titulo", ""),
                "anio": info.get("anio", ""),
                "generos": info.get("generos", []),
                "sinopsis": info.get("sinopsis", ""),
                "reparto": info.get("reparto", ""),
                "poster_url": info.get("poster_url", ""),
                "score_hibrido": round(score, 4),
                "score_cf": 0.0,
                "score_cb": round(score, 4),
                "explicacion": f"Perfil inicial generado según tus géneros: {generos_txt}",
            })
        return resultados[:n]

    def obtener_estadisticas_usuario(self, user_id: int) -> dict:
        """Devuelve un resumen del perfil del usuario para mostrar en la barra lateral."""
        valoraciones_u = self.valoraciones_df[self.valoraciones_df["user_id"] == user_id]
        if valoraciones_u.empty:
            raise ErrorColdStart(f"No hay valoraciones para el usuario {user_id}.")

        conteo_generos = {}
        for _, fila in valoraciones_u.iterrows():
            info = self._catalogo.get(int(fila["movie_id"]), {})
            peso = float(fila["rating"])
            for g in info.get("generos", []):
                conteo_generos[g] = conteo_generos.get(g, 0.0) + peso

        top_generos = sorted(conteo_generos, key=conteo_generos.get, reverse=True)[:4]

        favoritas = valoraciones_u.sort_values(["rating", "timestamp"], ascending=[False, False]).head(5)
        historial = []
        for _, fila in favoritas.iterrows():
            mid = int(fila["movie_id"])
            info = self._catalogo.get(mid, {})
            historial.append({
                "movie_id": mid,
                "titulo": info.get("titulo", f"Película {mid}"),
                "rating": float(fila["rating"]),
                "generos": info.get("generos", []),
            })

        return {
            "n_valoraciones": int(len(valoraciones_u)),
            "media_valoraciones": round(float(valoraciones_u["rating"].mean()), 2),
            "generos_favoritos": top_generos,
            "historial": historial,
        }

    def _redactar_explicacion(
        self,
        s_cf: float,
        s_cb: float,
        alpha: float,
        nota_estimada: float,
        titulo_ref: str | None,
        sim_ref: float,
    ) -> str:
        """Construye un motivo claro y comprensible debajo de cada recomendación."""
        sim_pct = int(round(sim_ref * 100))

        if alpha >= 0.75 or (s_cf > s_cb + 0.18):
            return f"Muy valorada por perfiles parecidos al tuyo (estimación: {nota_estimada:.1f}/5)"

        if titulo_ref and (s_cb >= s_cf or alpha <= 0.3):
            return f"Parecida a '{titulo_ref}' de tu historial (similitud NLP: {sim_pct}%)"

        if titulo_ref:
            return f"Equilibrio entre tus valoraciones y películas similares a '{titulo_ref}'"

        return f"Recomendación híbrida ({int(alpha * 100)}% colaborativo / {int((1 - alpha) * 100)}% contenido)"


# Alias por compatibilidad
ColdStartException = ErrorColdStart
HybridEngine = MotorHibrido
