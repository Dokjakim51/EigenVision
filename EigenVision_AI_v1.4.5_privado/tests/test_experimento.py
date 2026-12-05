import unittest
from pathlib import Path
import numpy as np
from src.experimento import comparar_componentes
from main import nombre_grafica, parsear_argumentos

class TestExperimentoPCA(unittest.TestCase):
    def test_comparacion_pca(self):
        X = np.random.default_rng(42).random((20, 16))
        filas = comparar_componentes(X, [2,5,10,12])
        self.assertEqual([f['componentes'] for f in filas], [2,5,10,12])
        self.assertTrue(all(a['varianza_pct'] <= b['varianza_pct']+1e-9 for a,b in zip(filas, filas[1:])))
        self.assertTrue(all(a['error_reconstruccion_mse'] >= b['error_reconstruccion_mse']-1e-9 for a,b in zip(filas, filas[1:])))
        self.assertEqual(filas[0]['dimensiones'], [20,2])
    def test_limita_rango(self):
        X = np.random.default_rng(1).random((4, 20))
        self.assertEqual(comparar_componentes(X,[12])[0]['componentes'], 3)
    def test_parametros_invalidos(self):
        with self.assertRaises(ValueError):
            comparar_componentes(np.ones((5,3)),[2])
    def test_nombre_grafico_distinto(self):
        self.assertNotEqual(nombre_grafica(Path('A/foto.jpg')),nombre_grafica(Path('B/foto.jpg')))
    def test_modo_comparar(self):
        self.assertEqual(parsear_argumentos(['--modo','comparar']).lista_pca,[2,5,10,12])
