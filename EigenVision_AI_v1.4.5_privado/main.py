"""Demostración educativa de detección facial y clasificación PCA + KNN.

Las fotografías se mantienen fuera del repositorio y se procesan localmente.
"""
from __future__ import annotations
import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.calidad import auditar_datos, listar_imagenes
from src.camara import ejecutar_camara
from src.imagenes import cargar_dataset, cargar_imagen_vector, crear_detector_rostros
from src.modelo import ReconocedorEigenfaces
from src.visualizacion import guardar_eigenfaces, guardar_resultado, guardar_resumen_pruebas

BASE = Path(__file__).resolve().parent
DATOS_REALES = BASE / 'datos' 


def parsear_argumentos(argv=None):
    p = argparse.ArgumentParser(description='Eigenfaces (PCA) + KNN: proyecto educativo, no autenticación segura.')
    p.add_argument('--modo', choices=('menu', 'diagnostico', 'imagenes', 'evaluar', 'camara', 'comparar'), default='evaluar',
                   help='Por defecto abre el panel visual y evalúa fotos locales si existen.')
    p.add_argument('--datos', type=Path, default=DATOS_REALES,
                   help='Carpeta local con personas/ y prueba/. Por defecto: datos/.')
    p.add_argument('--imagen', type=Path, help='Analizar una fotografía particular (modo imágenes).')
    p.add_argument('--camara', type=int, default=0)
    p.add_argument('--componentes', type=int, default=12)
    p.add_argument('--lista-pca', nargs='+', type=int, default=[2, 5, 10, 12], help='Componentes para el experimento comparativo.')
    p.add_argument('--vecinos', type=int, default=3)
    p.add_argument('--tamano', nargs=2, type=int, metavar=('ANCHO', 'ALTO'), default=(80, 80))
    p.add_argument('--umbral', type=float, help='Distancia máxima PCA para aceptar un rostro conocido. Requiere calibración.')
    p.add_argument('--graficas', action='store_true', help='Guarda figuras e imágenes de prueba SOLO en el equipo local.')
    p.add_argument('--ventana', action='store_true', help='Abre el panel visual de pruebas.')
    args = p.parse_args(argv)
    # Sin parámetros: VS Code abre la interfaz y evalúa fotos locales si hay datos suficientes.
    parametros = sys.argv[1:] if argv is None else argv
    if not parametros:
        args.ventana = True
        args.graficas = True
    elif args.ventana:
        args.graficas = True
    return args


def carpeta_datos(args):
    return args.datos.expanduser().resolve()


def auditar(args):
    raiz = carpeta_datos(args)
    datos = auditar_datos(raiz / 'personas', raiz / 'prueba')
    print(datos.mostrar())
    return datos


def entrenar(args):
    revision = auditar(args)
    if not revision.valido:
        raise ValueError('Corrige los problemas de los datos mostrados antes de entrenar.')
    raiz = carpeta_datos(args)
    X, y, _ = cargar_dataset(raiz / 'personas', tuple(args.tamano), detectar_rostros=True)
    modelo = ReconocedorEigenfaces(tuple(args.tamano), args.componentes, args.vecinos)
    modelo.entrenar(X, y)
    print('\nModelo entrenado:')
    print(f' Muestras={len(X)} | clases={len(set(y))} | PCA={modelo.pca.n_components_} componentes | KNN={modelo.clasificador.n_neighbors}')
    print(' IMPORTANTE: ningún porcentaje de vecinos KNN indica exactitud ni probabilidad de identidad.')
    if modelo.umbral_desconocido is None and args.umbral is None:
        print(' AVISO: sin umbral válido para rechazar personas desconocidas; usa datos mejores o valida uno manual.')
    return modelo


def rutas_prueba(args, para_evaluar=False):
    raiz = carpeta_datos(args) / 'prueba'
    if args.imagen is not None:
        return [args.imagen.expanduser().resolve()]
    rutas = listar_imagenes(raiz)
    if para_evaluar:
        rutas = [p for p in rutas if p.parent != raiz]
    return rutas


def nombre_grafica(ruta):
    # Evita colisiones entre nombres iguales de distintas carpetas.
    sufijo = sha256(str(ruta.resolve()).encode('utf-8')).hexdigest()[:12]
    return f'resultado_{ruta.stem}_{sufijo}.png'


def ejecutar_imagenes(args, modelo, evaluar=False):
    rutas = rutas_prueba(args, para_evaluar=evaluar)
    if not rutas:
        raise ValueError('No hay imágenes. Para evaluar, ubícalas en datos/prueba/NOMBRE/*.jpg.')
    detector = crear_detector_rostros()
    root_test = carpeta_datos(args) / 'prueba'
    resultados, verdad, predicciones, graficas = [], [], [], []
    for ruta in rutas:
        matriz, vector = cargar_imagen_vector(ruta, tuple(args.tamano), detector)
        res = modelo.predecir(vector, permitir_desconocido=True, umbral=args.umbral)
        esperada = ruta.parent.name if ruta.parent != root_test and args.imagen is None else None
        if evaluar:
            if esperada is None:
                raise ValueError('La evaluación exige datos/prueba/NOMBRE/foto.jpg (nombres de categoría).')
            verdad.append(esperada)
            predicciones.append(res.etiqueta)
        print(f'{ruta.name}: {res.etiqueta} | apoyo KNN={res.apoyo_vecinos:.2f} | distancia PCA={res.distancia_vecino_mas_cercano:.3f}'
              + (f' | etiqueta esperada={esperada}' if evaluar else ''))
        resultados.append({
            'archivo': ruta.name, 'etiqueta_esperada': esperada, 'prediccion': res.etiqueta,
            'apoyo_vecinos_no_probabilidad': round(res.apoyo_vecinos, 5),
            'distancia_pca': round(res.distancia_vecino_mas_cercano, 5),
        })
        if args.graficas:
            graficas.append((matriz, ruta.name, res))
            destino = BASE / 'resultados' / nombre_grafica(ruta)
            guardar_resultado(matriz, ruta.name, res, destino)

    metricas = None
    if evaluar:
        metricas = {
            'numero_muestras_independientes': len(verdad),
            'exactitud': float(accuracy_score(verdad, predicciones)),
            'etiquetas': sorted(set(verdad) | set(predicciones)),
        }
        metricas['matriz_confusion'] = confusion_matrix(verdad, predicciones, labels=metricas['etiquetas']).tolist()
        print(f'\nEXACTITUD CON ESTAS {len(verdad)} IMÁGENES DE PRUEBA: {metricas["exactitud"]*100:.1f}%')
        print(classification_report(verdad, predicciones, zero_division=0))
        print('Advertencia: unas pocas fotografías NO garantizan que funcionará igual con nuevas personas o luces.')

    if args.graficas:
        carpeta = BASE / 'resultados'
        carpeta.mkdir(exist_ok=True)
        guardar_eigenfaces(modelo, carpeta / 'eigenfaces.png')
        guardar_resumen_pruebas(graficas, carpeta / 'resumen_reconocimientos.png')
        (carpeta / 'resultados.json').write_text(
            json.dumps({'pruebas': resultados, 'metricas': metricas}, ensure_ascii=False, indent=2), encoding='utf-8'
        )
        print(f'Imágenes y resumen guardados aquí: {carpeta}')
    if evaluar and args.ventana:
        abrir_panel_visual(graficas, resultados, metricas, modelo, args)
    return 0



def abrir_panel_visual(graficas, resultados, metricas, modelo=None, args=None):
    from src.interfaz import Laboratorio
    Laboratorio(graficas, resultados, metricas, modelo, args or parsear_argumentos([])).run()


def ejecutar(args):
    if any(n <= 0 for n in args.tamano):
        raise ValueError('El ancho y el alto deben ser positivos.')
    if args.imagen:
        args.modo = 'imagenes'
    if args.modo == 'diagnostico':
        return 0 if auditar(args).valido else 2
    if args.modo == 'menu':
        print('=== EIGENFACES + KNN ===')
        print('1. Auditar fotografías\n2. Reconocer imágenes\n3. Evaluar con fotos independientes\n4. Cámara\n0. Salir')
        opciones = {'1': 'diagnostico', '2': 'imagenes', '3': 'evaluar', '4': 'camara', '0': 'salir'}
        args.modo = opciones.get(input('Elige una opción: ').strip(), 'salir')
        if args.modo == 'salir':
            return 0
        if args.modo == 'diagnostico':
            return 0 if auditar(args).valido else 2

    if args.ventana and args.modo == 'evaluar':
        raiz = carpeta_datos(args)
        revision = auditar_datos(raiz / 'personas', raiz / 'prueba')
        if not revision.valido or not listar_imagenes(raiz / 'prueba'):
            print('No hay fotografías suficientes para evaluar. Se abre el panel de instrucciones.')
            print('Añade imágenes locales autorizadas en datos/personas/ y datos/prueba/.')
            abrir_panel_visual([], [], None)
            return 0

    if args.modo == 'comparar':
        from src.experimento import ejecutar_comparacion
        return ejecutar_comparacion(args, carpeta_datos(args), BASE / 'resultados')
    modelo = entrenar(args)
    print(modelo.resumen_matematico())
    if args.modo in ('imagenes', 'evaluar'):
        if args.modo == 'evaluar' and args.imagen:
            raise ValueError('Para evaluar no uses --imagen: separa fotos de prueba por carpeta.')
        return ejecutar_imagenes(args, modelo, evaluar=(args.modo == 'evaluar'))
    if args.modo == 'camara':
        return ejecutar_camara(modelo, args.camara, args.umbral)
    raise ValueError(f'Modo no soportado: {args.modo}')

if __name__ == '__main__':
    try:
        sys.exit(ejecutar(parsear_argumentos()))
    except (ValueError, OSError, RuntimeError) as exc:
        print(f'\n[ERROR] {exc}', file=sys.stderr)
        sys.exit(1)
