"""Prepara dos categorías Olivetti localmente; los alias son ficticios."""
from pathlib import Path
from PIL import Image
from sklearn.datasets import fetch_olivetti_faces

BASE = Path(__file__).resolve().parent
SUJETOS = {0: 'Daniel', 1: 'María'}


def destino(raiz, alias, i):
    return raiz / ('personas' if i < 7 else 'prueba') / alias / f'foto_{i+1:02}.png'


def guardar_olivetti(dataset, raiz=BASE / 'datos'):
    # Validar los dos sujetos antes de escribir archivos.
    grupos = {alias: dataset.images[dataset.target == sujeto] for sujeto, alias in SUJETOS.items()}
    for alias, fotos in grupos.items():
        if len(fotos) != 10:
            raise ValueError(f'Se esperaban 10 imágenes de Olivetti para {alias}.')
    for alias, fotos in grupos.items():
        for i, foto in enumerate(fotos):
            archivo = destino(raiz, alias, i)
            archivo.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray((foto * 255).astype('uint8')).resize((256, 256)).save(archivo)
            (archivo.parent / '.rostros_precortados').touch()


def preparar(raiz=BASE / 'datos'):
    # Evita categorías duplicadas si se mezclan versiones sin querer.
    for part in ('personas', 'prueba'):
        if (raiz / part / 'Persona_B').exists():
            raise ValueError('Se encontró Persona_B de una versión anterior. Extrae 1.4.5 en una carpeta nueva.')
    esperados = [destino(raiz, alias, i) for alias in SUJETOS.values() for i in range(10)]
    if all(p.is_file() for p in esperados):
        for alias in SUJETOS.values():
            for part in ('personas', 'prueba'):
                (raiz / part / alias / '.rostros_precortados').touch()
        print('Las 20 fotografías Olivetti ya están disponibles.')
        return
    print('Preparando Olivetti Faces (requiere Internet si no hay caché local)...', flush=True)
    guardar_olivetti(fetch_olivetti_faces(), raiz)
    print('20 fotografías académicas guardadas: 14 entrenamiento, 6 evaluación.')


if __name__ == '__main__':
    preparar()
