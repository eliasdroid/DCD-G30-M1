
# 📊 Proyecto de Análisis de Restaurantes - DCD-G30

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Educational-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Completed-success.svg)]()

Este proyecto forma parte del **examen final del módulo 1 del diplomado de ciencia de datos G30** y presenta un análisis completo de datos de restaurantes utilizando técnicas avanzadas de machine learning y análisis exploratorio de datos (EDA).

## 🎯 Objetivo Principal

Desarrollar un sistema de análisis que permita:
- **Análisis Exploratorio de Datos (EDA)** completo de restaurantes
- **Selección inteligente de variables** predictivas
- **Reducción de dimensiones** mediante Análisis de Componentes Principales (PCA)
- **Clustering de restaurantes** basado en características similares
- **Visualización interactiva** de resultados

---

## 📁 Estructura del Proyecto

```
├── 📂 code/                           # Código principal del proyecto
│   ├── 📄 DCD-G30-M1.ipynb           # Notebook principal con análisis completo
│   ├── 📂 modules/                    # Módulos Python reutilizables
│   ├───├── 📂 plots/                    # Módulos Python visualización
│   ├───├───├── interactive.py        # Funciones de procesamiento de datos
│   │   ├── preprocessing.py        # Funciones de visualización
│   │   ├── categorization.py          # Funciones de para la categorización de variables
│   │   └── utils.py             # Funciones de utilería
│   └── 📄 restaurants_eda.csv        # Dataset procesado para EDA
├── 📂 data/                           # Datasets originales
│   ├── 📄 cuisine.csv                # Datos de cocinas
│   ├── 📄 hours.csv                  # Horarios de operación
│   ├── 📄 parking.csv                # Información de estacionamiento
│   ├── 📄 payment_methods.csv        # Métodos de pago
│   ├── 📄 ratings.csv                # Calificaciones de usuarios
│   ├── 📄 restaurants.csv            # Información principal de restaurantes
│   ├── 📄 usercuisine.csv            # Preferencias de cocina por usuario
│   ├── 📄 userpayment.csv            # Métodos de pago por usuario
│   └── 📄 users.csv                  # Datos de usuarios
├── 🖼️ codePCA.png                     # Visualización de resultados PCA
└── 📄 README.md                       # Este archivo
```

---

## 🛠️ Stack Tecnológico

### Core Technologies
- **Python 3.10+** - Lenguaje principal
- **Jupyter Notebook** - Entorno de desarrollo

### Data Science & Machine Learning
- **Pandas** - Manipulación y análisis de datos
- **NumPy** - Computación numérica
- **Scikit-learn** - Machine learning y PCA
- **SciPy** - Algoritmos científicos

### Visualization
- **Plotly** - Visualizaciones interactivas
- **Seaborn** - Visualizaciones estadísticas
- **Matplotlib** - Gráficos básicos


## 📊 Metodología de Análisis

### 1. **Análisis Exploratorio de Datos (EDA)**
- Limpieza y preparación de datos
- Identificación de valores faltantes y atípicos
- Análisis de distribuciones y correlaciones
- Manejo de categorías raras y outliers

### 2. **Selección de Variables**
- Análisis de correlación entre variables
- Identificación de predictores clave
- Feature engineering y transformaciones
- Validación de importancia de variables

### 3. **Reducción de Dimensiones (PCA)**
- Normalización de datos
- Aplicación de Análisis de Componentes Principales
- Interpretación de componentes principales
- Visualización de varianza explicada

### 4. **Clustering de Restaurantes**
- Aplicación de algoritmos de clustering (K-means, DBSCAN)
- Optimización de hiperparámetros
- Evaluación de calidad de clusters
- Interpretación de grupos formados

---

### 🔍 Variables Predictivas Identificadas
- **Calificación promedio** del restaurante
- **Número de reseñas** recibidas
- **Tipo de cocina** ofrecida
- **Métodos de pago** aceptados
- **Horarios de operación**

### 📊 Reducción de Dimensiones
- **PCA aplicado** exitosamente
- **Varianza explicada** optimizada
- **Visualización mejorada** de clusters
- **Interpretabilidad** de resultados

### 🎯 Clusters Identificados
- **Restaurantes de alta gama** (alta calificación, pocas reseñas)
- **Restaurantes populares** (alta calificación, muchas reseñas)
- **Restaurantes emergentes** (calificación media, crecimiento)
- **Restaurantes especializados** (cocinas únicas)

### 📱 Visualización Interactiva
- **Gráficos interactivos** con Plotly
- **Mapas de calor** de correlaciones
- **Scatter plots** de clusters
- **Dashboard** de resultados

---

## 🎓 Aprendizajes del Proyecto

### Técnicas Aplicadas
- ✅ **Data Cleaning** y preprocessing
- ✅ **Exploratory Data Analysis**
- ✅ **Feature Selection** y engineering
- ✅ **Dimensionality Reduction** con PCA
- ✅ **Clustering Algorithms**
- ✅ **Data Visualization**

### Habilidades Desarrolladas
- 🔧 **Python** para análisis de datos
- 📊 **Machine Learning** aplicado
- 📈 **Visualización** de datos
- 📝 **Documentación** técnica
- 🤝 **Trabajo colaborativo**

---

## 📋 Requisitos del Examen

### ✅ Criterios Cumplidos
- [x] Análisis exploratorio completo de datos
- [x] Manejo de valores atípicos y categorías raras
- [x] Selección de variables predictivas
- [x] Reducción de dimensiones con PCA
- [x] Clustering de restaurantes
- [x] Interpretación de resultados
- [x] Visualización interactiva
---

## 📄 Licencia

Este proyecto es parte del diplomado **DCD-G30** y está destinado únicamente para **fines educativos**.

- **Uso**: Solo para aprendizaje académico
- **Distribución**: No permitida sin autorización
- **Modificación**: Permitida para estudiantes del curso

---

## 👥 Autores

- **Elias Cuahutencos Rojas*** - [GitHub](https://github.com/eliasdroid)

### Agradecimientos
- Profesor del curso DCD-G30
- Comunidad de data science

---

## 📞 Contacto

- **Email**: aka_droid@hotmail.com
- **GitHub**: [@eliasdroid](https://github.com/eliasdroid)

---

