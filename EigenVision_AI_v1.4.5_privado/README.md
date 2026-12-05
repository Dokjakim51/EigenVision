# EigenVision AI 1.4.5

### Reconocimiento facial mediante PCA, Eigenfaces y KNN

EigenVision AI es una aplicación educativa desarrollada en Python, orientada al estudio de las operaciones matriciales y su aplicación en la inteligencia artificial mediante el reconocimiento facial.

El proyecto permite transformar imágenes en matrices numéricas, reducir su dimensionalidad mediante el análisis de componentes principales (PCA), visualizar patrones faciales y realizar clasificaciones experimentales utilizando el algoritmo de vecinos más cercanos (KNN).

---

## 1. Objetivo del proyecto

Demostrar cómo las operaciones del álgebra matricial permiten procesar, representar, reducir y comparar imágenes digitales dentro de una aplicación de inteligencia artificial.

Entre los principales conceptos matemáticos utilizados se encuentran:

- Representación de imágenes mediante matrices.
- Vectorización de imágenes.
- Normalización de datos.
- Cálculo del rostro promedio.
- Resta de matrices.
- Transposición de matrices.
- Multiplicación matricial.
- Valores y vectores propios.
- Análisis de componentes principales (PCA).
- Reducción de dimensionalidad.
- Distancia euclidiana.

---

## 2. Características principales

- Interfaz gráfica organizada en cinco secciones.
- Detección facial mediante cámara en tiempo real.
- Clasificación experimental mediante PCA y KNN.
- Procesamiento de fotografías almacenadas localmente.
- Visualización de matrices y fórmulas matemáticas.
- Visualización del rostro promedio y las Eigenfaces.
- Comparación de diferentes cantidades de componentes principales.
- Análisis de la varianza explicada.
- Cálculo del error de reconstrucción.
- Evaluación de las predicciones del modelo.
- Matriz de confusión.
- Auditoría de fotografías y detección de duplicados.
- Generación de resultados experimentales.
- Preparación automática de fotografías académicas.
- Instalación automática de dependencias.
- Pruebas automatizadas del funcionamiento del código.

---

## 3. Tecnologías utilizadas

| Tecnología | Función |
|---|---|
| Python 3.12 | Lenguaje principal de programación. |
| NumPy | Operaciones matriciales y cálculos numéricos. |
| Pillow | Procesamiento y transformación de imágenes. |
| Matplotlib | Generación de gráficos y visualizaciones. |
| Scikit-learn | Implementación de PCA y KNN. |
| OpenCV | Detección facial y funcionamiento de la cámara. |
| Tkinter | Desarrollo de la interfaz gráfica. |
| Unittest | Ejecución de pruebas automatizadas. |
| Batch | Automatización de la instalación y ejecución en Windows. |

---

## 4. Funcionamiento del modelo

### 4.1. Procesamiento de imágenes

Las fotografías se convierten a escala de grises y se ajustan a una resolución de 80 × 80 píxeles.

Cada imagen contiene 6,400 valores numéricos, los cuales se normalizan entre 0 y 1 y posteriormente se convierten en un vector.

Al reunir los vectores de las fotografías de entrenamiento, se obtiene la matriz original X.

### 4.2. Operaciones matriciales

El programa calcula el rostro promedio de las fotografías de entrenamiento y lo resta de los datos originales.

La matriz centrada se obtiene mediante:

    Xc = X - media

Posteriormente, se construye la matriz de relación entre muestras:

    G = (Xc × Xcᵀ) / (n - 1)

Donde:

- X representa la matriz original.
- Xc representa la matriz centrada.
- G representa la matriz de relación.
- n representa la cantidad de fotografías de entrenamiento.

Los valores propios de G permiten analizar el rango y la variación de los datos.

### 4.3. Análisis de componentes principales

PCA permite identificar las principales direcciones de variación de las imágenes mediante la descomposición en valores singulares (SVD).

La proyección de los datos se representa mediante:

    Y = Xc × W

Donde W contiene las direcciones principales obtenidas mediante PCA.

De esta manera, es posible representar una fotografía utilizando una cantidad considerablemente menor de variables.

### 4.4. Clasificación mediante KNN

El algoritmo KNN compara las representaciones reducidas de las fotografías utilizando la distancia euclidiana.

Los vecinos más próximos reciben mayor peso en la clasificación.

La categoría obtenida representa una coincidencia experimental con los datos de entrenamiento, no una verificación definitiva de identidad.

---

## 5. Interfaz de EigenVision AI

La aplicación está organizada en cinco secciones principales.

| Sección | Descripción |
|---|---|
| 01. Resumen | Presenta los indicadores generales y el funcionamiento matemático del modelo. |
| 02. Cámara local | Permite detectar rostros y realizar clasificaciones experimentales en tiempo real. |
| 03. Evaluación | Presenta las predicciones, los aciertos, la exactitud experimental y las distancias. |
| 04. Laboratorio PCA | Permite visualizar matrices, fórmulas, Eigenfaces y comparar componentes principales. |
| 05. Auditoría | Analiza la distribución de fotografías, los duplicados y la separación de los conjuntos de datos. |

### Laboratorio PCA

El laboratorio permite estudiar:

- Dimensiones de las matrices.
- Fórmulas matemáticas.
- Valores propios.
- Rostro promedio.
- Eigenfaces.
- Varianza explicada.
- Reducción dimensional.
- Error cuadrático medio de reconstrucción.
- Comparación de 2, 5, 10 y 12 componentes principales, según los datos disponibles.

La comparación de componentes analiza la representación y reconstrucción de imágenes, no la exactitud de clasificación.

---

## 6. Estructura del proyecto

    EigenVision-AI/
    │
    ├── main.py
    ├── INICIAR.bat
    ├── preparar_datos.py
    ├── requirements.txt
    ├── README.md
    ├── .gitignore
    │
    ├── src/
    │   ├── _init_.py
    │   ├── calidad.py
    │   ├── camara.py
    │   ├── experimento.py
    │   ├── imagenes.py
    │   ├── interfaz.py
    │   ├── modelo.py
    │   └── visualizacion.py
    │
    ├── tests/
    │   ├── test_experimento.py
    │   ├── test_imagenes_precortadas.py
    │   ├── test_inicio_limpio.py
    │   ├── test_interfaz.py
    │   ├── test_preparacion_datos.py
    │   └── test_proyecto.py
    │
    ├── datos/               # Almacenamiento local
    │   ├── personas/
    │   └── prueba/
    │
    └── resultados/          # Almacenamiento local

### Descripción de los archivos

| Archivo o carpeta | Función |
|---|---|
| main.py | Punto de entrada y coordinación de la aplicación. |
| INICIAR.bat | Preparación automática del entorno y ejecución del programa. |
| preparar_datos.py | Descarga y organización de fotografías académicas. |
| requirements.txt | Dependencias necesarias para ejecutar la aplicación. |
| calidad.py | Auditoría y control de calidad de los datos. |
| camara.py | Procesamiento de la cámara y detección facial. |
| experimento.py | Comparación experimental de componentes PCA. |
| imagenes.py | Procesamiento, normalización y vectorización de imágenes. |
| interfaz.py | Interfaz gráfica y componentes visuales. |
| modelo.py | Operaciones matriciales, PCA, Eigenfaces y clasificación KNN. |
| visualizacion.py | Generación de gráficos y representaciones visuales. |
| tests/ | Pruebas automatizadas. |
| datos/ | Fotografías de entrenamiento y evaluación almacenadas localmente. |
| resultados/ | Evidencias y resultados experimentales locales. |
| .gitignore | Exclusión de archivos privados y temporales del repositorio. |

---

## 7. Instalación y ejecución

### Requisitos

- Windows.
- Python 3.12.
- Tkinter.
- Conexión a Internet durante la primera ejecución, si las dependencias o los datos académicos no están disponibles.
- Cámara web opcional.
- Visual Studio Code recomendado.

### Inicio automático

1. Descargar el proyecto desde GitHub.
2. Extraer los archivos en una carpeta nueva.
3. Abrir la carpeta en Visual Studio Code.
4. Abrir una terminal.
5. Ejecutar:

powershell
.\INICIAR.bat


El iniciador realiza automáticamente las siguientes operaciones:

- Creación del entorno virtual.
- Comprobación de las bibliotecas.
- Instalación de las dependencias necesarias.
- Preparación de las fotografías académicas.
- Ejecución del archivo principal.
- Apertura de la interfaz gráfica.

No es necesario instalar cada biblioteca manualmente.

### Instalación manual alternativa

powershell
python -m venv .venv


powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt


powershell
.\.venv\Scripts\python.exe preparar_datos.py


powershell
.\.venv\Scripts\python.exe main.py


---

## 8. Organización de las fotografías

Las fotografías se organizan en dos conjuntos independientes: entrenamiento y evaluación.

    datos/
    ├── personas/
    │   ├── Yeilyn/
    │   ├── Daniel/
    │   └── María/
    │
    └── prueba/
        ├── Yeilyn/
        ├── Daniel/
        └── María/

La categoría Yeilyn corresponde a fotografías personales utilizadas en la demostración experimental.

Daniel y María son etiquetas ficticias asignadas a dos sujetos diferentes del conjunto académico Olivetti Faces.

Las fotografías académicas se preparan automáticamente mediante el archivo preparar_datos.py.

Las fotografías personales deben incorporarse localmente y no se incluyen en el repositorio público.

Para agregar una nueva categoría, se debe crear una carpeta con el alias correspondiente dentro de personas y otra dentro de prueba.

Se recomienda utilizar fotografías con diferentes expresiones, posiciones e iluminación.

Se requieren al menos dos categorías y tres fotografías distintas de entrenamiento por categoría.

Las imágenes de entrenamiento y evaluación no deben repetirse.

---

## 9. Configuración experimental

La evaluación documentada de EigenVision AI 1.4.5 utilizó tres categorías y un total de 40 fotografías.

| Categoría | Entrenamiento | Evaluación | Total |
|---|---:|---:|---:|
| Yeilyn | 13 | 7 | 20 |
| Daniel | 7 | 3 | 10 |
| María | 7 | 3 | 10 |
| *Total* | *27* | *13* | *40* |

### Parámetros del modelo

| Parámetro | Valor |
|---|---|
| Resolución de imágenes | 80 × 80 píxeles |
| Valores originales por imagen | 6,400 |
| Componentes PCA | 12 |
| Vecinos KNN | 3 |
| Métrica de comparación | Distancia euclidiana |
| Ponderación KNN | Por distancia |
| Categorías | 3 |

---

## 10. Dimensiones de las matrices

| Matriz | Dimensiones | Descripción |
|---|---|---|
| X | 27 × 6,400 | Datos originales. |
| Xc | 27 × 6,400 | Datos centrados. |
| G | 27 × 27 | Relación entre muestras. |
| W | 6,400 × 12 | Direcciones principales. |
| Y | 27 × 12 | Proyección de los datos mediante PCA. |

La proyección matricial se representa de la siguiente manera:

    (27 × 6,400) × (6,400 × 12) = (27 × 12)

Cada fotografía pasa de estar representada por 6,400 valores a solamente 12 componentes principales.

---

## 11. Resultados experimentales

### EigenVision AI 1.4.5

| Indicador | Resultado |
|---|---:|
| Categorías evaluadas | 3 |
| Fotografías de entrenamiento | 27 |
| Fotografías de evaluación | 13 |
| Fotografías totales | 40 |
| Predicciones correctas | 12 |
| Predicciones incorrectas | 1 |
| Exactitud experimental | 92.3 % |
| Varianza explicada | 92.67 % |
| Reducción dimensional | 99.8125 % |

### Cálculo de la exactitud

    Exactitud = (12 / 13) × 100

    Exactitud ≈ 92.3 %

### Cálculo de la reducción dimensional

    Reducción = (1 - 12 / 6400) × 100

    Reducción = 99.8125 %

Los resultados demuestran que es posible reducir considerablemente la cantidad de variables utilizadas para representar las imágenes, conservando gran parte de su variación.

Estos valores corresponden a la evaluación experimental documentada y pueden variar al modificar las fotografías, las categorías o los parámetros del modelo.

---

## 12. Pruebas automatizadas

El proyecto incorpora pruebas automatizadas para comprobar diferentes componentes de la aplicación.

Entre los aspectos evaluados se encuentran:

- Procesamiento de imágenes.
- Compatibilidad con rostros previamente recortados.
- Preparación automática de fotografías.
- Separación de los conjuntos de datos.
- Operaciones del modelo.
- Comparación de componentes principales.
- Componentes de la interfaz gráfica.
- Inicio desde un entorno limpio.

Durante la revisión técnica de la versión 1.4.5 se superaron 21 pruebas automatizadas.

Para ejecutarlas:

powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v


Estas pruebas verifican componentes del software, pero no garantizan precisión biométrica ni el funcionamiento de todas las cámaras físicas.

---

## 13. Comandos adicionales

### Diagnóstico

powershell
.\.venv\Scripts\python.exe main.py --modo diagnostico


### Evaluación con gráficos

powershell
.\.venv\Scripts\python.exe main.py --modo evaluar --graficas


### Comparación de componentes PCA

powershell
.\.venv\Scripts\python.exe main.py --modo comparar


Los resultados y gráficos generados se almacenan localmente en la carpeta resultados.

---

## 14. Historial consolidado y contribuciones

### Versión 0.0 — Estructura inicial


- Organización inicial de la estructura del proyecto.
- Incorporación de main.py como archivo principal.
- Organización de la carpeta src y sus módulos.
- Organización de las fotografías mediante la carpeta datos.
- Separación de los conjuntos de entrenamiento y evaluación.
- Incorporación de requirements.txt.
- Procesamiento y transformación de imágenes en matrices.
- Implementación base del modelo PCA y KNN.
- Incorporación de funciones de detección facial y cámara.
- Organización de los resultados experimentales.
- Visualización inicial de las operaciones matriciales.



### Versión 0.1 — Personalización y ampliación

- Personalización inicial del proyecto.
- Incorporación del panel de operaciones matriciales.
- Comparación experimental de componentes PCA.
- Mejoras en la auditoría de fotografías.
- Generación de nombres únicos para los resultados.
- Exclusión de fotografías privadas.
- Ampliación de las pruebas automatizadas.

### Versión 0.1.1 — Compatibilidad de imágenes

- Compatibilidad con rostros académicos previamente recortados.
- Mejoras en el procesamiento de fotografías.
- Corrección de mensajes de error.
- Identificación de rutas de archivos durante el diagnóstico.

### Versión 1.2 — Automatización

- Consolidación del sistema de inicio automático.
- Preparación del entorno virtual.
- Instalación automática de dependencias.
- Preparación local de fotografías de Olivetti Faces.
- Selección de fotografías válidas para entrenamiento y evaluación.

### Versión 1.3 — Interfaz gráfica

- Rediseño de la interfaz gráfica.
- Organización en cinco secciones principales.
- Incorporación del laboratorio PCA.
- Visualización integrada de resultados.
- Evaluación mediante tablas.
- Visualización de Eigenfaces.
- Reutilización del modelo entrenado durante la ejecución.
- Liberación de la cámara al cambiar de sección.

### Versión 1.4 — Consolidación

- Organización y limpieza del código.
- Actualización de la documentación.
- Mejora de los nombres de las pruebas.
- Eliminación de importaciones innecesarias.
- Consolidación de los archivos de distribución.
- Separación de los archivos públicos y privados.
- Conservación del funcionamiento del modelo PCA y KNN.

### Versión 1.4.5 — Ampliación experimental

- Actualización de la identificación visual de la versión.
- Personalización de las etiquetas de clasificación.
- Incorporación de una tercera categoría.
- Configuración de las categorías Yeilyn, Daniel y María.
- Preparación automática de dos sujetos del conjunto Olivetti Faces.
- Ampliación a 40 fotografías experimentales.
- Entrenamiento con 27 imágenes.
- Evaluación mediante 13 imágenes independientes del entrenamiento.
- Actualización de las dimensiones de las matrices.
- Ampliación de las pruebas automatizadas.
- Actualización de los resultados experimentales y la documentación.
- Conservación de la arquitectura matemática PCA y KNN.

---

## 15. Privacidad y limitaciones

EigenVision AI es una aplicación experimental con fines educativos.

No constituye un sistema de autenticación, identificación biométrica definitiva o control de seguridad.

El modelo no dispone de un umbral calibrado de rechazo de identidades desconocidas. Una predicción representa la categoría que el clasificador considera más cercana.

La exactitud experimental no garantiza el mismo rendimiento con fotografías diferentes, nuevas personas o distintas condiciones ambientales.

Las diferencias entre las fuentes de fotografías también pueden influir en los resultados.

Por motivos de privacidad, las fotografías personales, las capturas privadas, los resultados locales y el entorno virtual no se incluyen en el repositorio público.

---

## 16. Información académica

*Proyecto:* EigenVision AI 1.4.5

*Investigación:* Aplicación de las operaciones matriciales en inteligencia artificial.

*Tema:* Reconocimiento facial mediante PCA y Eigenfaces.

*Estudiante:* Yeilyn Suarez Sánchez

*Asignatura:* Álgebra Matricial

*Docente:* Ramón Emmanuel Álvarez Santana

*Carrera:* Tecnología en Inteligencia Artificial

*Institución:* Instituto Tecnológico de las Américas (ITLA)

*Año:* 2026

---

## 17. Referencias técnicas y procedencia

- [Olivetti Faces — AT&T Laboratories](https://cam-orl.co.uk/facedatabase.html/)
- [Documentación de Scikit-learn](https://scikit-learn.org/)
- [Documentación de NumPy](https://numpy.org/doc/)
- [Documentación de OpenCV](https://docs.opencv.org/)
- Sirovich y Kirby (1987). Low-dimensional procedure for the characterization of human faces.
- Turk y Pentland (1991). Eigenfaces for Recognition.

---

## EigenVision AI 1.4.5

*Álgebra matricial aplicada a la inteligencia artificial.*

Proyecto académico de reconocimiento facial, reducción de dimensionalidad y visión artificial mediante Python, PCA, Eigenfaces y KNN.