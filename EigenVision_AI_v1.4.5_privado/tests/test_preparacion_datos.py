from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from PIL import Image
from preparar_datos import guardar_olivetti, preparar, SUJETOS

class TestPreparacion(TestCase):
    def test_distribucion_y_marcadores(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = SimpleNamespace(images=np.random.default_rng(42).random((20,64,64)), target=np.repeat([0,1],10))
            guardar_olivetti(fake, root)
            for sujeto, alias in SUJETOS.items():
                for part, count in [('personas',7),('prueba',3)]:
                    p=root/part/alias
                    self.assertEqual(len(list(p.glob('*.png'))),count)
                    self.assertTrue((p/'.rostros_precortados').exists())
                train = {p.name for p in (root/'personas'/alias).glob('*.png')}
                test = {p.name for p in (root/'prueba'/alias).glob('*.png')}
                self.assertFalse(train & test)
                expected = Image.fromarray((fake.images[sujeto*10]*255).astype('uint8')).resize((256,256))
                with Image.open(root/'personas'/alias/'foto_01.png') as saved:
                    np.testing.assert_array_equal(np.asarray(saved),np.asarray(expected))
            with patch('preparar_datos.fetch_olivetti_faces') as fetch:
                preparar(root)
                fetch.assert_not_called()
    def test_rechaza_dataset_incompleto(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = SimpleNamespace(images=np.zeros((10,64,64)), target=np.zeros(10))
            with self.assertRaises(ValueError):
                guardar_olivetti(fake, root)
            self.assertFalse((root/'personas').exists())
    def test_no_mezclar_versiones(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'personas'/'Persona_B').mkdir(parents=True)
            with self.assertRaises(ValueError):
                preparar(root)
