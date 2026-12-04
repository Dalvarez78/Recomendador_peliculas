"""Filtrado colaborativo mediante factorización de matrices (SVD truncado)."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

RUTA_MODELO_CF = Path(__file__).resolve().parent.parent / "data" / "cf_model.pkl"


class FiltroColaborativo:
    """Predice valoraciones usuario-película buscando patrones latentes con SVD."""

    def __init__(self, n_factores: int = 15):
        self.n_factores = n_factores
        self.U = None
        self.sigma = None
        self.Vt = None
        self.medias_usuario = None
        self.user_ids = None
        self.movie_ids = None
        self.mapa_usuarios = {}
        self.mapa_peliculas = {}
        self.metricas = {"rmse_test": None, "mae_test": None, "rmse_train": None}
        self.entrenado = False

    def _descomponer_svd(self, tabla_ratings: pd.DataFrame):
        """Aplica SVD centrando cada usuario por su media para reducir sesgos."""
        matriz = tabla_ratings.pivot_table(
            index="user_id", columns="movie_id", values="rating"
        )
        medias = matriz.mean(axis=1)
        centrada = matriz.sub(medias, axis=0).fillna(0.0)

        k = min(self.n_factores, min(centrada.shape) - 1)
        matriz_dispersa = csr_matrix(centrada.values, dtype=np.float32)
        U, sigma, Vt = svds(matriz_dispersa, k=k)

        # svds devuelve los valores singulares en orden ascendente; los invertimos
        orden = np.argsort(sigma)[::-1]
        U = U[:, orden].astype(np.float32)
        sigma = sigma[orden].astype(np.float32)
        Vt = Vt[orden, :].astype(np.float32)

        return (
            U,
            sigma,
            Vt,
            medias.values.astype(np.float32),
            matriz.index.to_numpy(),
            matriz.columns.to_numpy(),
        )

    def _evaluar_holdout(self, valoraciones_df: pd.DataFrame) -> dict:
        """Evalúa el error real (RMSE y MAE) en un 20% de valoraciones no vistas."""
        rng = np.random.default_rng(42)
        mascara_test = rng.random(len(valoraciones_df)) < 0.20
        df_train = valoraciones_df[~mascara_test]
        df_test = valoraciones_df[mascara_test]

        if df_train.empty or df_test.empty:
            return {"rmse_test": 0.0, "mae_test": 0.0, "rmse_train": 0.0}

        U, sigma, Vt, medias, u_ids, m_ids = self._descomponer_svd(df_train)
        mapa_u = {int(uid): idx for idx, uid in enumerate(u_ids)}
        mapa_m = {int(mid): idx for idx, mid in enumerate(m_ids)}

        # Predicción vectorizada sobre los pares observados en test y entrenamiento
        def _calcular_errores(df_sub: pd.DataFrame):
            u_idx = df_sub["user_id"].map(mapa_u)
            m_idx = df_sub["movie_id"].map(mapa_m)
            valido = u_idx.notna() & m_idx.notna()
            ui = u_idx[valido].astype(int).to_numpy()
            mi = m_idx[valido].astype(int).to_numpy()
            reales = df_sub.loc[valido, "rating"].to_numpy(dtype=np.float64)

            preds = np.sum((U[ui] * sigma) * Vt[:, mi].T, axis=1) + medias[ui]
            preds = np.clip(preds, 1.0, 5.0)
            return preds - reales

        arr_test = _calcular_errores(df_test)
        arr_train = _calcular_errores(df_train)
        return {
            "rmse_test": round(float(np.sqrt(np.mean(arr_test ** 2))), 4),
            "mae_test": round(float(np.mean(np.abs(arr_test))), 4),
            "rmse_train": round(float(np.sqrt(np.mean(arr_train ** 2))), 4),
        }

    def entrenar(self, valoraciones_df: pd.DataFrame, forzar: bool = False):
        """Entrena el modelo SVD o lo carga desde disco si ya está guardado."""
        if not forzar and RUTA_MODELO_CF.exists():
            try:
                self._cargar_modelo()
                return self
            except Exception:
                pass

        self.metricas = self._evaluar_holdout(valoraciones_df)

        (
            self.U,
            self.sigma,
            self.Vt,
            self.medias_usuario,
            self.user_ids,
            self.movie_ids,
        ) = self._descomponer_svd(valoraciones_df)

        self.mapa_usuarios = {int(uid): idx for idx, uid in enumerate(self.user_ids)}
        self.mapa_peliculas = {int(mid): idx for idx, mid in enumerate(self.movie_ids)}
        self.entrenado = True
        self._guardar_modelo()
        return self

    def predecir_fila_usuario(self, user_id: int) -> np.ndarray | None:
        """Devuelve un vector con la nota predicha (1 a 5) para cada película."""
        if not self.entrenado:
            return None
        idx = self.mapa_usuarios.get(int(user_id))
        if idx is None:
            return None
        preds = (self.U[idx] * self.sigma) @ self.Vt + self.medias_usuario[idx]
        return np.clip(preds, 1.0, 5.0)

    def predecir_puntuacion(self, user_id: int, movie_id: int) -> float:
        """Devuelve la puntuación predicha normalizada entre 0 y 1."""
        if not self.entrenado:
            return 0.0
        i = self.mapa_usuarios.get(int(user_id))
        j = self.mapa_peliculas.get(int(movie_id))
        if i is None or j is None:
            return 0.0
        pred = float(np.dot(self.U[i] * self.sigma, self.Vt[:, j]) + self.medias_usuario[i])
        pred = min(5.0, max(1.0, pred))
        return (pred - 1.0) / 4.0

    def recomendar_usuario(self, user_id: int, n: int = 10, vistas=None):
        """Devuelve [(movie_id, score_normalizado), ...] y un booleano de cold start."""
        preds = self.predecir_fila_usuario(user_id)
        if preds is None:
            return [], True

        vistas_set = set(int(m) for m in (vistas or []))
        resultados = []
        for col_idx, pred in enumerate(preds):
            mid = int(self.movie_ids[col_idx])
            if mid in vistas_set:
                continue
            score_norm = float((pred - 1.0) / 4.0)
            resultados.append((mid, score_norm, float(pred)))

        resultados.sort(key=lambda x: x[1], reverse=True)
        return [(mid, score) for mid, score, _ in resultados[:n]], False

    def obtener_historial(self, user_id: int, valoraciones_df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
        """Devuelve las n películas mejor valoradas por un usuario."""
        df_usuario = valoraciones_df[valoraciones_df["user_id"] == user_id]
        if df_usuario.empty:
            return pd.DataFrame(columns=["movie_id", "rating"])
        return (
            df_usuario[["movie_id", "rating"]]
            .sort_values("rating", ascending=False)
            .head(n)
            .reset_index(drop=True)
        )

    def obtener_rmse(self) -> float:
        """Devuelve el RMSE medido sobre el conjunto de validación (escala 1-5)."""
        val = self.metricas.get("rmse_test")
        return float(val) if val is not None else float("nan")

    def _guardar_modelo(self):
        RUTA_MODELO_CF.parent.mkdir(parents=True, exist_ok=True)
        datos = {
            "U": self.U,
            "sigma": self.sigma,
            "Vt": self.Vt,
            "medias_usuario": self.medias_usuario,
            "user_ids": self.user_ids,
            "movie_ids": self.movie_ids,
            "metricas": self.metricas,
            "n_factores": self.n_factores,
        }
        with open(RUTA_MODELO_CF, "wb") as archivo:
            pickle.dump(datos, archivo, protocol=pickle.HIGHEST_PROTOCOL)

    def _cargar_modelo(self):
        with open(RUTA_MODELO_CF, "rb") as archivo:
            datos = pickle.load(archivo)
        # Si el pkl antiguo tenía predictions_df sin matrices U/sigma/Vt, forzamos reentrenar
        if "U" not in datos:
            raise ValueError("Formato antiguo de modelo CF; reentrenando.")
        self.U = datos["U"]
        self.sigma = datos["sigma"]
        self.Vt = datos["Vt"]
        self.medias_usuario = datos["medias_usuario"]
        self.user_ids = datos["user_ids"]
        self.movie_ids = datos["movie_ids"]
        self.metricas = datos.get("metricas", self.metricas)
        self.n_factores = datos.get("n_factores", self.n_factores)
        self.mapa_usuarios = {int(uid): idx for idx, uid in enumerate(self.user_ids)}
        self.mapa_peliculas = {int(mid): idx for idx, mid in enumerate(self.movie_ids)}
        self.entrenado = True


# Alias por compatibilidad
CollaborativeFilter = FiltroColaborativo
