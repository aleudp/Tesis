# Modelado y simulación comparativa de comunicación semántica en sistemas VLC

Este repositorio contiene el código fuente, los datos experimentales y las referencias bibliográficas utilizadas en el desarrollo de la tesis para optar al título de Ingeniero Civil en Informática y Telecomunicaciones.

**Autor:** Alejandro Eugenio Arratia Pavat  
**Universidad Diego Portales**

## Estructura del Repositorio

El proyecto está organizado de la siguiente manera:

### Carpetas de Documentación y Datos

* **`Papers y referencias/`**
    * Contiene la bibliografía y los papers fundamentales utilizados como base teórica.
    * Incluye el archivo `referencias.bib` utilizado para la bibliografía en LaTeX.

* **`Resultados preliminares/`**
    * Almacena los datos crudos (raw data) obtenidos directamente de las simulaciones, antes de cualquier post-procesamiento.

* **`Resultados procesados/`**
    * Contiene la información final lista para análisis: tablas resumidas, datos normalizados y gráficos promedio generados a partir de los resultados preliminares.

---

### Código Fuente

El flujo de trabajo de la simulación se divide en los siguientes scripts:

#### 1. Preprocesamiento de Datos
* **`preprocess_imagenet_val.py`**
    * Script encargado de preparar el dataset. Toma la base de datos de 50,000 imágenes (ImageNet) y las transforma al formato estándar requerido por el modelo (224x224 píxeles).

#### 2. Modelo Semántico
* **`semantic_model.py`**
    * Implementa la lógica de Inteligencia Artificial. Se encarga de realizar el *encoding* y *decoding* de las imágenes para extraer y reconstruir la información semántica.

#### 3. Simulación del Canal VLC (MATLAB)
* **`simVLC_baseline_huffman_semantic.m`**
    * **Código principal.** Realiza el procesamiento completo del canal VLC.
    * Simula y compara los diferentes modos de transmisión: Baseline, Huffman y Semántico.

#### 4. Análisis de Resultados
* **`analyze_vlc_results.py`**
    * Toma los archivos de la carpeta `Resultados preliminares`, los procesa estadísticamente y genera los archivos finales ubicados en `Resultados procesados`.

## Requisitos

* **Python 3.x** (para los modelos de ML y procesamiento de datos).
* **MATLAB** (para la simulación del canal óptico).

---
*Diciembre 2025*
