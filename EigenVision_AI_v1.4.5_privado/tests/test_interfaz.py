from unittest import TestCase
from src.interfaz import resumen

class TestResumen(TestCase):
    def test_sin_datos(self):
        self.assertEqual(resumen(None),(0,0,'—'))
    def test_metricas(self):
        self.assertEqual(resumen({'numero_muestras_independientes':10,'exactitud':0.9}),(10,9,'90.0%'))
