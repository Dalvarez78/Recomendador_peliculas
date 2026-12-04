"""Carga, limpieza y enriquecimiento del dataset MovieLens 100k."""

import io
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

RUTA_DATOS = Path(__file__).resolve().parent.parent / "data"
RUTA_RAW = RUTA_DATOS / "raw"
RUTA_PELICULAS = RUTA_DATOS / "movies_enriched.pkl"
RUTA_VALORACIONES = RUTA_DATOS / "ratings.pkl"

URL_MOVIELENS = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

COLUMNAS_GENEROS = [
    "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]

# Metadatos reales verificados para 40 películas clave de MovieLens 100k.
# Las sinopsis van en inglés porque el modelo NLP (all-MiniLM-L6-v2) está entrenado en ese idioma.
PELICULAS_DESTACADAS = {
    1: {
        "sinopsis": "A cowboy doll is profoundly threatened and jealous when a new spaceman action figure supplants him as top toy in a boy's bedroom.",
        "reparto": "Tom Hanks, Tim Allen, Don Rickles, Jim Varney",
    },
    7: {
        "sinopsis": "In a future world devastated by disease, a convict is sent back in time to gather information about the man-made virus that wiped out most of humanity.",
        "reparto": "Bruce Willis, Madeleine Stowe, Brad Pitt, Christopher Plummer",
    },
    12: {
        "sinopsis": "A sole survivor tells the twisted story of how five notorious criminals were drawn together for a dangerous heist orchestrated by Keyser Soze.",
        "reparto": "Kevin Spacey, Gabriel Byrne, Benicio Del Toro, Chazz Palminteri",
    },
    22: {
        "sinopsis": "Scottish warrior William Wallace leads his countrymen in a fierce rebellion to free Scotland from the tyranny of King Edward I of England.",
        "reparto": "Mel Gibson, Sophie Marceau, Patrick McGoohan, Catherine McCormack",
    },
    28: {
        "sinopsis": "NASA must devise a strategy to return Apollo 13 to Earth safely after the spacecraft undergoes massive internal damage in deep space.",
        "reparto": "Tom Hanks, Bill Paxton, Kevin Bacon, Gary Sinise, Ed Harris",
    },
    50: {
        "sinopsis": "Luke Skywalker joins forces with a Jedi Knight, a cocky pilot, and two droids to save the galaxy from the Empire's Death Star.",
        "reparto": "Mark Hamill, Harrison Ford, Carrie Fisher, Alec Guinness",
    },
    56: {
        "sinopsis": "The lives of two mob hitmen, a boxer, a gangster and his wife intertwine in four tales of crime, dark humor and redemption.",
        "reparto": "John Travolta, Uma Thurman, Samuel L. Jackson, Bruce Willis",
    },
    64: {
        "sinopsis": "Over the course of several years, two imprisoned convicts form a deep friendship, finding solace and eventual redemption through acts of decency.",
        "reparto": "Tim Robbins, Morgan Freeman, Bob Gunton, William Sadler",
    },
    69: {
        "sinopsis": "The history of the United States from the 1950s to the 70s unfolds from the perspective of an Alabama man with an extraordinary, kind heart.",
        "reparto": "Tom Hanks, Robin Wright, Gary Sinise, Sally Field",
    },
    79: {
        "sinopsis": "Dr. Richard Kimble, unjustly accused of murdering his wife, escapes custody and must find the real killer while pursued by a relentless U.S. Marshal.",
        "reparto": "Harrison Ford, Tommy Lee Jones, Sela Ward, Julianne Moore",
    },
    82: {
        "sinopsis": "A pragmatic paleontologist touring a theme park island of cloned dinosaurs must protect two children after a power failure lets the creatures loose.",
        "reparto": "Sam Neill, Laura Dern, Jeff Goldblum, Richard Attenborough",
    },
    89: {
        "sinopsis": "A blade runner must pursue and terminate four replicants who stole a ship in space and returned to Earth in a dystopian cyberpunk future.",
        "reparto": "Harrison Ford, Rutger Hauer, Sean Young, Edward James Olmos",
    },
    96: {
        "sinopsis": "A cyborg, identical to the one who failed to kill Sarah Connor, must now protect her ten-year-old son John from a more advanced liquid-metal terminator.",
        "reparto": "Arnold Schwarzenegger, Linda Hamilton, Edward Furlong, Robert Patrick",
    },
    98: {
        "sinopsis": "A young F.B.I. cadet must confide in an incarcerated and manipulative cannibal psychiatrist to catch another serial killer.",
        "reparto": "Jodie Foster, Anthony Hopkins, Scott Glenn, Ted Levine",
    },
    100: {
        "sinopsis": "Jerry Lundegaard's inept kidnapping scheme in snowy Minnesota falls apart due to his bumbling henchmen and persistent police officer Marge Gunderson.",
        "reparto": "Frances McDormand, William H. Macy, Steve Buscemi, Peter Stormare",
    },
    121: {
        "sinopsis": "The aliens arrive with massive spaceships to destroy Earth, and mankind's best weapon against superior technology is unity and courage.",
        "reparto": "Will Smith, Bill Pullman, Jeff Goldblum, Mary McDonnell",
    },
    127: {
        "sinopsis": "The aging patriarch of an organized crime dynasty transfers control of his clandestine empire to his reluctant youngest son Michael.",
        "reparto": "Marlon Brando, Al Pacino, James Caan, Robert Duvall, Diane Keaton",
    },
    135: {
        "sinopsis": "After uncovering a mysterious monolith buried beneath the Lunar surface, mankind sets off on a spacecraft journey toward Jupiter with AI computer HAL 9000.",
        "reparto": "Keir Dullea, Gary Lockwood, William Sylvester, Douglas Rain",
    },
    144: {
        "sinopsis": "An off-duty New York police officer tries to save his estranged wife and others taken hostage by terrorists inside a Los Angeles skyscraper on Christmas Eve.",
        "reparto": "Bruce Willis, Alan Rickman, Bonnie Bedelia, Reginald VelJohnson",
    },
    168: {
        "sinopsis": "King Arthur and his Knights of the Round Table embark on a surreal, absurd and hilarious search for the Holy Grail across medieval Britain.",
        "reparto": "Graham Chapman, John Cleese, Eric Idle, Terry Gilliam, Michael Palin",
    },
    172: {
        "sinopsis": "After the Rebels are overpowered by the Empire on the ice planet Hoth, Luke Skywalker begins Jedi training with Yoda while Darth Vader pursues his friends.",
        "reparto": "Mark Hamill, Harrison Ford, Carrie Fisher, Billy Dee Williams",
    },
    173: {
        "sinopsis": "A bedridden boy's grandfather reads him the story of a farmboy-turned-pirate who encounters giants, swordsmen and obstacles to reunite with his true love.",
        "reparto": "Cary Elwes, Robin Wright, Mandy Patinkin, Andre the Giant",
    },
    174: {
        "sinopsis": "Archaeologist Indiana Jones races against Nazi agents across Egypt to locate the legendary Ark of the Covenant before they can claim its power.",
        "reparto": "Harrison Ford, Karen Allen, Paul Freeman, John Rhys-Davies",
    },
    176: {
        "sinopsis": "Decades after surviving the Nostromo, Ellen Ripley returns to the moon LV-426 with a unit of colonial marines to investigate a silent colony overrun by aliens.",
        "reparto": "Sigourney Weaver, Michael Biehn, Carrie Henn, Paul Reiser",
    },
    179: {
        "sinopsis": "In a dystopian Britain, charismatic delinquent Alex DeLarge undergoes an experimental behavioral conditioning treatment after being imprisoned for violent crimes.",
        "reparto": "Malcolm McDowell, Patrick Magee, Michael Bates, Warren Clarke",
    },
    181: {
        "sinopsis": "After rescuing Han Solo from Jabba the Hutt, the Rebels attempt to destroy the second Death Star while Luke confronts Darth Vader and the Emperor.",
        "reparto": "Mark Hamill, Harrison Ford, Carrie Fisher, Ian McDiarmid",
    },
    182: {
        "sinopsis": "The true story of Henry Hill and his rise and fall inside the New York mafia alongside volatile associates Jimmy Conway and Tommy DeVito.",
        "reparto": "Ray Liotta, Robert De Niro, Joe Pesci, Lorraine Bracco",
    },
    183: {
        "sinopsis": "The crew of the commercial space tug Nostromo encounters a deadly extraterrestrial creature after investigating a distress call on an uncharted moon.",
        "reparto": "Sigourney Weaver, Tom Skerritt, John Hurt, Ian Holm",
    },
    185: {
        "sinopsis": "A Phoenix secretary embezzles money and checks into the isolated Bates Motel run by a disturbed young man under the control of his mother.",
        "reparto": "Anthony Perkins, Janet Leigh, Vera Miles, John Gavin",
    },
    191: {
        "sinopsis": "The life, brilliance and tragic downfall of Wolfgang Amadeus Mozart as told by his jealous Viennese court rival Antonio Salieri.",
        "reparto": "F. Murray Abraham, Tom Hulce, Elizabeth Berridge, Simon Callow",
    },
    195: {
        "sinopsis": "A cybernetic assassin is sent back in time from 2029 to 1984 to kill Sarah Connor, whose unborn son will one day save humanity from machines.",
        "reparto": "Arnold Schwarzenegger, Linda Hamilton, Michael Biehn, Paul Winfield",
    },
    202: {
        "sinopsis": "A cynical TV weatherman finds himself inexplicably trapped in a time loop, forcing him to relive February 2nd in Punxsutawney over and over.",
        "reparto": "Bill Murray, Andie MacDowell, Chris Elliott, Stephen Tobolowsky",
    },
    204: {
        "sinopsis": "Teenager Marty McFly is accidentally sent thirty years into the past in a time-traveling DeLorean invented by eccentric scientist Doc Brown.",
        "reparto": "Michael J. Fox, Christopher Lloyd, Lea Thompson, Crispin Glover",
    },
    210: {
        "sinopsis": "When his father disappears while searching for the Holy Grail, Indiana Jones follows his clues across Venice and the Middle East.",
        "reparto": "Harrison Ford, Sean Connery, Denholm Elliott, Alison Doody",
    },
    234: {
        "sinopsis": "When a giant man-eating great white shark menaces a summer beach town, a police chief, a marine biologist and a grizzled fisherman set out to hunt it.",
        "reparto": "Roy Scheider, Robert Shaw, Richard Dreyfuss, Lorraine Gary",
    },
    258: {
        "sinopsis": "Dr. Ellie Arroway discovers a genuine radio signal from extraterrestrial intelligence, sparking global debate over building a mysterious transport machine.",
        "reparto": "Jodie Foster, Matthew McConaughey, James Woods, John Hurt",
    },
    288: {
        "sinopsis": "A year after the murder of her mother, a teenager and her friends are stalked by a masked killer who tests their knowledge of horror movie rules.",
        "reparto": "Neve Campbell, Courteney Cox, David Arquette, Drew Barrymore",
    },
    302: {
        "sinopsis": "In 1950s Los Angeles, three very different policemen investigate a brutal diner massacre that uncovers deep corruption and Hollywood secrets.",
        "reparto": "Kevin Spacey, Russell Crowe, Guy Pearce, Kim Basinger",
    },
    313: {
        "sinopsis": "A seventeen-year-old aristocrat falls in love with a kind but penniless artist aboard the luxurious and ill-fated R.M.S. Titanic.",
        "reparto": "Leonardo DiCaprio, Kate Winslet, Billy Zane, Kathy Bates",
    },
    318: {
        "sinopsis": "In German-occupied Poland during World War II, industrialist Oskar Schindler gradually risks everything to save more than a thousand Jewish refugees.",
        "reparto": "Liam Neeson, Ben Kingsley, Ralph Fiennes, Caroline Goodall",
    },
    405: {
        "sinopsis": "An American secret agent framed for the deaths of his team must uncover the real mole inside the IMF while pulling off an impossible heist.",
        "reparto": "Tom Cruise, Jon Voight, Emmanuelle Beart, Jean Reno",
    },
    423: {
        "sinopsis": "A lonely boy befriends a gentle alien stranded on Earth and helps him build a makeshift device to phone home before government agents capture him.",
        "reparto": "Henry Thomas, Drew Barrymore, Dee Wallace, Peter Coyote",
    },
    475: {
        "sinopsis": "Mark Renton struggles to break free from heroin addiction and his chaotic circle of friends in Edinburgh in search of a normal life.",
        "reparto": "Ewan McGregor, Ewen Bremner, Jonny Lee Miller, Robert Carlyle",
    },
    483: {
        "sinopsis": "In World War II Casablanca, a cynical American nightclub owner must choose between his love for a woman and helping her resistance-leader husband escape.",
        "reparto": "Humphrey Bogart, Ingrid Bergman, Paul Henreid, Claude Rains",
    },
}


def descargar_movielens(ruta_raw: Path = RUTA_RAW) -> Path:
    """Descarga y descomprime MovieLens 100k si no está ya en disco."""
    carpeta_ml = ruta_raw / "ml-100k"
    if (carpeta_ml / "u.data").exists() and (carpeta_ml / "u.item").exists():
        return carpeta_ml

    ruta_raw.mkdir(parents=True, exist_ok=True)
    print(f"Descargando MovieLens 100k desde {URL_MOVIELENS}...")

    respuesta = requests.get(URL_MOVIELENS, timeout=60)
    respuesta.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(respuesta.content)) as zf:
        zf.extractall(ruta_raw)

    return carpeta_ml


def _limpiar_titulo_y_anio(titulo_bruto: str):
    """Separa el título del año que viene entre paréntesis al final y corrige artículos."""
    coincidencia = re.search(r"\((\d{4})\)\s*$", str(titulo_bruto))
    if coincidencia:
        anio = int(coincidencia.group(1))
        titulo = titulo_bruto[:coincidencia.start()].strip()
    else:
        anio = None
        titulo = str(titulo_bruto).strip()

    # MovieLens guarda "Godfather, The" en lugar de "The Godfather"
    for sufijo, prefijo in [(", The", "The "), (", A", "A "), (", An", "An ")]:
        if titulo.endswith(sufijo):
            titulo = prefijo + titulo[: -len(sufijo)]
            break

    return titulo, anio


def _buscar_poster_tmdb(titulo: str, anio, api_key: str) -> str:
    """Consulta opcional a TMDB si el usuario configura TMDB_API_KEY en el entorno."""
    if not api_key:
        return ""
    try:
        params = {"api_key": api_key, "query": titulo}
        if anio:
            params["year"] = int(anio)
        resp = requests.get(
            "https://api.themoviedb.org/3/search/movie",
            params=params,
            timeout=5,
        )
        if resp.ok:
            resultados = resp.json().get("results", [])
            if resultados and resultados[0].get("poster_path"):
                return f"https://image.tmdb.org/t/p/w342{resultados[0]['poster_path']}"
    except Exception:
        pass
    return ""


def construir_tabla_peliculas(carpeta_ml: Path) -> pd.DataFrame:
    """Lee u.item y genera el DataFrame de películas enriquecido."""
    columnas = ["movie_id", "titulo_raw", "fecha_estreno", "fecha_video", "imdb_url"] + COLUMNAS_GENEROS
    peliculas = pd.read_csv(
        carpeta_ml / "u.item",
        sep="|",
        encoding="latin-1",
        header=None,
        names=columnas,
    )

    peliculas["generos"] = peliculas[COLUMNAS_GENEROS].apply(
        lambda fila: [g for g, activo in zip(COLUMNAS_GENEROS, fila) if activo == 1 and g != "unknown"],
        axis=1,
    )

    titulos_limpios = peliculas["titulo_raw"].apply(_limpiar_titulo_y_anio)
    peliculas["titulo"] = titulos_limpios.apply(lambda x: x[0])
    peliculas["anio"] = titulos_limpios.apply(lambda x: x[1])

    peliculas["sinopsis"] = ""
    peliculas["reparto"] = ""
    peliculas["poster_url"] = ""

    for mid, info in PELICULAS_DESTACADAS.items():
        mascara = peliculas["movie_id"] == mid
        if mascara.any():
            peliculas.loc[mascara, "sinopsis"] = info["sinopsis"]
            peliculas.loc[mascara, "reparto"] = info["reparto"]

    # Si hay clave de TMDB en variables de entorno, intentamos traer pósters reales para las destacadas
    tmdb_key = os.getenv("TMDB_API_KEY", "").strip()
    if tmdb_key:
        for mid in PELICULAS_DESTACADAS:
            mascara = peliculas["movie_id"] == mid
            if mascara.any():
                fila = peliculas.loc[mascara].iloc[0]
                peliculas.loc[mascara, "poster_url"] = _buscar_poster_tmdb(
                    fila["titulo"], fila["anio"], tmdb_key
                )

    def _armar_texto_nlp(fila) -> str:
        generos_txt = ", ".join(fila["generos"]) if fila["generos"] else "General"
        partes = [f"{fila['titulo']} ({fila['anio'] or ''}). Genres: {generos_txt}."]
        if fila["sinopsis"]:
            partes.append(fila["sinopsis"])
        if fila["reparto"]:
            partes.append(f"Cast: {fila['reparto']}.")
        return " ".join(partes)

    peliculas["texto_combinado"] = peliculas.apply(_armar_texto_nlp, axis=1)

    columnas_finales = [
        "movie_id", "titulo", "anio", "generos",
        "sinopsis", "reparto", "poster_url", "texto_combinado",
    ]
    return peliculas[columnas_finales].copy()


def construir_tabla_valoraciones(carpeta_ml: Path) -> pd.DataFrame:
    """Lee u.data con todas las valoraciones de los usuarios."""
    return pd.read_csv(
        carpeta_ml / "u.data",
        sep="\t",
        header=None,
        names=["user_id", "movie_id", "rating", "timestamp"],
    )


def _generar_datos_respaldo():
    """Genera un dataset sintético mínimo si falla la descarga y no hay datos previos."""
    rng = np.random.default_rng(42)
    generos_base = ["Action", "Comedy", "Drama", "Sci-Fi", "Thriller", "Romance"]
    n_pelis = 120
    peliculas = pd.DataFrame({
        "movie_id": np.arange(1, n_pelis + 1),
        "titulo": [f"Película de Ejemplo {i + 1}" for i in range(n_pelis)],
        "anio": rng.integers(1985, 2024, n_pelis),
        "generos": [list(rng.choice(generos_base, size=2, replace=False)) for _ in range(n_pelis)],
        "sinopsis": [""] * n_pelis,
        "reparto": [""] * n_pelis,
        "poster_url": [""] * n_pelis,
    })
    peliculas["texto_combinado"] = peliculas.apply(
        lambda f: f"{f['titulo']} ({f['anio']}). Genres: {', '.join(f['generos'])}.",
        axis=1,
    )

    n_ratings = 3000
    valoraciones = pd.DataFrame({
        "user_id": rng.integers(1, 81, n_ratings),
        "movie_id": rng.integers(1, n_pelis + 1, n_ratings),
        "rating": rng.integers(1, 6, n_ratings).astype(float),
        "timestamp": rng.integers(880000000, 900000000, n_ratings),
    })
    return peliculas, valoraciones


def cargar_datos(recargar: bool = False):
    """Carga (peliculas_df, valoraciones_df) usando caché en disco para arrancar rápido."""
    if not recargar and RUTA_PELICULAS.exists() and RUTA_VALORACIONES.exists():
        peliculas_df = pd.read_pickle(RUTA_PELICULAS)
        valoraciones_df = pd.read_pickle(RUTA_VALORACIONES)
        # Comprueba que tenga el esquema actual en español
        if "titulo" in peliculas_df.columns and "texto_combinado" in peliculas_df.columns:
            return peliculas_df, valoraciones_df

    try:
        carpeta_ml = descargar_movielens()
        peliculas_df = construir_tabla_peliculas(carpeta_ml)
        valoraciones_df = construir_tabla_valoraciones(carpeta_ml)
    except Exception as error:
        print(f"Aviso: no se pudo cargar MovieLens ({error}). Usando datos de respaldo.")
        peliculas_df, valoraciones_df = _generar_datos_respaldo()

    RUTA_DATOS.mkdir(parents=True, exist_ok=True)
    peliculas_df.to_pickle(RUTA_PELICULAS)
    valoraciones_df.to_pickle(RUTA_VALORACIONES)
    return peliculas_df, valoraciones_df


# Alias por compatibilidad
load_data = cargar_datos
