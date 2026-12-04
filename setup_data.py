"""Script para preparar los datos, entrenar el modelo SVD y precalcular los embeddings NLP."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.collaborative import FiltroColaborativo
from src.content_based import FiltroContenido
from src.data_loader import cargar_datos


def main():
    print("CineMatch - Preparando datos y modelos...")

    print("1/3 Cargando y enriqueciendo MovieLens 100k...")
    peliculas_df, valoraciones_df = cargar_datos(recargar=True)
    n_usuarios = valoraciones_df["user_id"].nunique()
    print(f"    Listo: {len(peliculas_df)} peliculas, {len(valoraciones_df)} valoraciones, {n_usuarios} usuarios.")

    print("2/3 Entrenando modelo SVD (Filtrado Colaborativo)...")
    cf = FiltroColaborativo(n_factores=50)
    cf.entrenar(valoraciones_df, forzar=True)
    print(
        f"    Metricas validacion (80/20) -> RMSE: {cf.metricas['rmse_test']:.4f} | "
        f"MAE: {cf.metricas['mae_test']:.4f}"
    )

    print("3/3 Generando embeddings NLP (all-MiniLM-L6-v2)...")
    cb = FiltroContenido()
    cb.construir_embeddings(peliculas_df, forzar=True)
    print(f"    Embeddings guardados: shape {cb.embeddings.shape}")

    print("\nTodo listo. Puedes abrir la app con: streamlit run app.py")


if __name__ == "__main__":
    main()
