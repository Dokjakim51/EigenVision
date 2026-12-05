"""Comparación educativa de dimensionalidad PCA sobre conjuntos fijos."""
import json
import numpy as np
from sklearn.decomposition import PCA
from .calidad import auditar_datos
from .imagenes import cargar_dataset


def comparar_componentes(X, cantidades):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) < 2 or not np.isfinite(X).all():
        raise ValueError('Se necesitan al menos dos muestras numéricas válidas.')
    if not cantidades or any(k < 1 for k in cantidades):
        raise ValueError('Los componentes deben ser positivos.')
    centrada = X - X.mean(axis=0)
    rango = np.linalg.matrix_rank(centrada)
    if rango < 1:
        raise ValueError('No hay variación suficiente para PCA.')
    filas = []
    for solicitados in dict.fromkeys(cantidades):
        k = min(solicitados, rango, X.shape[1], len(X)-1)
        pca = PCA(n_components=k, svd_solver='full')
        Y = pca.fit_transform(X)
        reconstruccion = pca.inverse_transform(Y)
        filas.append({'solicitados': int(solicitados), 'componentes': int(k),
                      'dimensiones': list(Y.shape),
                      'varianza_pct': float(100*pca.explained_variance_ratio_.sum()),
                      'reduccion_pct': float(100*(1-k/X.shape[1])),
                      'error_reconstruccion_mse': float(np.mean((X-reconstruccion)**2))})
    return filas


def ejecutar_comparacion(args, raiz, salida):
    revision = auditar_datos(raiz/'personas', raiz/'prueba')
    print(revision.mostrar())
    if not revision.valido:
        raise ValueError('Completa las categorías y corrige la auditoría antes de comparar.')
    X, _, _ = cargar_dataset(raiz/'personas', tuple(args.tamano), detectar_rostros=True)
    filas = comparar_componentes(X, args.lista_pca)
    print('\nPCA | Varianza (%) | Reducción (%) | Error de reconstrucción MSE')
    for f in filas:
        print(f"{f['solicitados']} → {f['componentes']} | {f['varianza_pct']:.3f} | {f['reduccion_pct']:.4f} | {f['error_reconstruccion_mse']:.8f}")
    salida.mkdir(parents=True, exist_ok=True)
    (salida/'comparacion_pca.json').write_text(json.dumps(filas, indent=2), encoding='utf-8')
    print('Comparación de reconstrucción sobre entrenamiento, no exactitud de reconocimiento.')
    return 0
