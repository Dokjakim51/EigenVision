from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image
from src.imagenes import cargar_imagen_vector

class TestEntradaPrecortada(unittest.TestCase):
    def test_marcador_explicito(self):
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / 'muestra.png'
            Image.fromarray(np.arange(64*64, dtype=np.uint8).reshape(64,64)).save(ruta)
            detector = Mock()
            detector.detectMultiScale.return_value = []
            with self.assertRaisesRegex(ValueError, 'muestra.png'):
                cargar_imagen_vector(ruta, (80,80), detector)
            detector.detectMultiScale.assert_called_once()
            detector.reset_mock()
            (ruta.parent / '.rostros_precortados').touch()
            matriz, vector = cargar_imagen_vector(ruta, (80,80), detector)
            detector.detectMultiScale.assert_not_called()
            self.assertEqual(matriz.shape, (80,80))
            self.assertEqual(vector.shape, (6400,))
            self.assertTrue(np.isfinite(vector).all())

    def test_archivo_invalido_no_se_acepta(self):
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / 'corrupta.png'
            ruta.write_bytes(b'invalida')
            (ruta.parent / '.rostros_precortados').touch()
            with self.assertRaises(OSError):
                cargar_imagen_vector(ruta, (80,80), Mock())
