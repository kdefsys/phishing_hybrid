# 🛡️ Detector Híbrido de Phishing

<div align="center">

**Sistema reproducible de clasificación defensiva para detectar intentos de phishing en correos electrónicos y URL.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Neural%20Networks-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## 📌 Descripción general

**phishing_hybrid** combina señales de texto, características léxicas y patrones de URL para clasificar ejemplos como **legítimos** o **phishing**. El proyecto implementa modelos basados en regresión logística, una red neuronal híbrida y un autoencoder que complementa la clasificación mediante detección de anomalías.

> El objetivo del proyecto es servir como herramienta de investigación y demostración defensiva. No reemplaza controles corporativos, gateways de correo, autenticación de correo, sandboxing ni el criterio de un analista de seguridad.

---

## 🎯 Características principales

| Característica | Descripción |
|---|---|
| 🔎 **Análisis de correo** | Procesa asunto y cuerpo para extraer TF-IDF y señales numéricas. |
| 🌐 **Análisis de URL** | Extrae características léxicas y TF-IDF de caracteres para detectar patrones sospechosos. |
| 🧠 **Red neuronal híbrida** | Procesa por separado las señales de texto y URL antes de fusionarlas. |
| 🚨 **Detección anómala** | Utiliza un autoencoder entrenado con ejemplos legítimos para medir errores de reconstrucción. |
| ⚖️ **Fusión calibrada** | Combina logits neuronales y anomalías mediante la mejor configuración hallada en validación. |
| 📊 **Evaluación completa** | Calcula precisión, sensibilidad, F1, ROC-AUC, PR-AUC y matrices de confusión. |
| 🧪 **Pruebas de robustez** | Evalúa ofuscación de URL, subdominios extra, paráfrasis y texto con presión artificial. |
| 🔁 **División sin fuga** | Crea particiones train, validation y test agrupadas por campaña, remitente o dominio. |

---

## 🧩 Arquitectura del sistema

```mermaid
flowchart LR
    A[CSV de correos o URL] --> B[Carga y normalización]
    B --> C[División por grupos]
    C --> D[Constructor de características]

    D --> E[Características TF-IDF + señales de texto]
    D --> F[Características TF-IDF + señales de URL]

    E --> G[Regresión logística]
    F --> G
    E --> H[Rama neuronal de texto]
    F --> I[Rama neuronal de URL]

    H --> J[Fusión neuronal]
    I --> J
    J --> K[Probabilidad de phishing]

    D --> L[Características numéricas]
    L --> M[Autoencoder]
    M --> N[Error de reconstrucción]

    K --> O[Fusión híbrida]
    N --> O
    O --> P[Umbral calibrado]
    P --> Q[Clasificación final]
```

### Flujo de decisión

1. Los datos se cargan desde uno o dos archivos CSV.
2. Los registros se agrupan y se dividen sin mezclar grupos entre particiones.
3. Se ajustan vectorizadores y escaladores únicamente con el conjunto de entrenamiento.
4. Se generan modelos base, una red neuronal híbrida y un autoencoder.
5. El umbral óptimo se selecciona exclusivamente con validación.
6. La evaluación final se ejecuta sobre datos de prueba no utilizados durante la calibración.

---

## 📂 Estructura del proyecto

```text
phishing_hybrid/
├── __init__.py       # Expone la versión del paquete
├── config.py         # Parámetros, rutas y configuración rápida
├── data.py           # Carga CSV, normalización y división agrupada
├── features.py       # TF-IDF y extracción de características
├── models.py         # Regresión logística, red neuronal y autoencoder
├── evaluation.py     # Métricas, umbrales y generación de gráficos
├── run.py            # Punto de entrada y orquestación del experimento
├── LICENSE           # Licencia MIT
└── .gitignore        # Archivos y carpetas excluidos de Git
```

### Descripción de los módulos

| Archivo | Responsabilidad |
|---|---|
| [`__init__.py`](./__init__.py) | Define el nombre de paquete y la versión `1.0.0`. |
| [`config.py`](./config.py) | Centraliza semillas, tamaños de partición, épocas, dimensión oculta y rutas de salida. |
| [`data.py`](./data.py) | Normaliza etiquetas, limpia correos, extrae URL y realiza divisiones por grupos. |
| [`features.py`](./features.py) | Construye representaciones TF-IDF y características léxicas de texto y URL. |
| [`models.py`](./models.py) | Entrena baselines logísticos, la red híbrida y el autoencoder. |
| [`evaluation.py`](./evaluation.py) | Selecciona umbrales, calcula métricas y exporta gráficas. |
| [`run.py`](./run.py) | Coordina todo el pipeline y genera los artefactos finales. |

---

## 🚀 Instalación

### 1. Crear un entorno virtual

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Instalar dependencias

El proyecto utiliza las siguientes bibliotecas:

```powershell
pip install numpy pandas scipy scikit-learn torch matplotlib
```

> El proyecto no incluye actualmente un archivo `requirements.txt`. Para una instalación reproducible en otros equipos, se recomienda fijar las versiones del entorno una vez validadas.

---

## ▶️ Uso

### 🔧 Ejecución rápida con datos sintéticos

Si no se proporcionan CSV, el programa genera internamente 600 ejemplos sintéticos:

```powershell
python -m phishing_hybrid.run --quick --output-dir artifacts
```

### 📧 Con un CSV de correos

```powershell
python -m phishing_hybrid.run --emails-csv datos/correos.csv --output-dir artifacts
```

### 🌐 Con un CSV de URL

```powershell
python -m phishing_hybrid.run --urls-csv datos/url.csv --output-dir artifacts
```

### 📥 Con ambos tipos de datos

```powershell
python -m phishing_hybrid.run `
  --emails-csv datos/correos.csv `
  --urls-csv datos/url.csv `
  --output-dir artifacts `
  --seed 42
```

---

## 🧾 Formato de los CSV

### Correos electrónicos

Columnas reconocidas:

| Columna | Requerida | Ejemplos |
|---|:---:|---|
| `label`, `target`, `class`, `is_phishing` o `phishing` | Sí | `1`, `0`, `phishing`, `legitimate` |
| `subject` o `title` / `asunto` | No | `Acción urgente: verifique su cuenta` |
| `body`, `text`, `content`, `message` o `email` | No | `Confirme su identidad en https://...` |
| `url`, `link`, `href` o `website` | No | `https://example.com/verify` |
| `sender`, `from`, `from_email` o `remitente` | No | `security@example.com` |
| `campaign`, `campaign_id`, `group` o `domain` | No | `campaign-01` |

Ejemplo:

```csv
subject,body,sender,campaign,label
"Actualización de cuenta","Verifique su cuenta inmediatamente","alerts@example.com","campaign-01",phishing
"Resumen semanal","Consulte el resumen del equipo","team@example.com","campaign-02",legitimate
```

### URL

Para archivos de URL, la columna de URL puede llamarse `url`, `link`, `href` o `website`.

```csv
url,label,campaign
https://secure-login.example/account/verify,1,campaign-a
https://portal.example/account/receipt,0,campaign-b
```

### Etiquetas admitidas

| Phishing | Legítimo |
|---|---|
| `1`, `phishing`, `phish`, `malicious`, `spam`, `fraud`, `yes`, `true` | `0`, `legitimate`, `legit`, `ham`, `benign`, `safe`, `no`, `false` |

---

## ⚙️ Configuración disponible

El comando acepta las siguientes opciones:

| Argumento | Predeterminado | Descripción |
|---|---:|---|
| `--emails-csv` | `None` | Ruta al CSV de correos. |
| `--urls-csv` | `None` | Ruta al CSV de URL. |
| `--output-dir` | `artifacts` | Carpeta donde se guardan resultados y gráficas. |
| `--seed` | `42` | Semilla para reproducibilidad. |
| `--quick` | `False` | Reduce vocabularios, dimensiones y épocas. |
| `--test-size` | `0.20` | Proporción aproximada destinada a prueba. |
| `--validation-size` | `0.20` | Proporción aproximada destinada a validación. |

---

## 🧠 Técnicas implementadas

### 1. Representación del texto

- TF-IDF con unigramas y bigramas.
- Hasta 1,400 características por defecto.
- 12 señales numéricas como longitud, mayúsculas, signos, presión, enlaces y etiquetas HTML.
- Los tokens URL presentes en el correo se sustituyen por `URLTOKEN`.

### 2. Representación de URL

- TF-IDF basado en caracteres con n-gramas de 3 a 5 caracteres.
- Hasta 700 características por defecto.
- Señales como longitud, entropía, subdominios, IP, punycode, acortadores y patrones de marcas.

### 3. Baselines

Se entrenan tres modelos de regresión logística:

- Texto únicamente.
- URL únicamente.
- Texto y URL combinados.

Todos utilizan balance de clases y el mismo mecanismo de selección de umbral.

### 4. Red neuronal híbrida

- Rama independiente para texto.
- Rama independiente para URL.
- Concatenación de ambas representaciones.
- Pérdida binary cross-entropy ponderada.
- Optimización AdamW y reducción dinámica de la tasa de aprendizaje.
- Early stopping según la pérdida de validación.

### 5. Autoencoder

- Se ajusta solamente con ejemplos legítimos del entrenamiento.
- Reconstruye las características numéricas de texto y URL.
- Utiliza el MSE de reconstrucción como puntuación de anomalía.

### 6. Fusión y calibración

La puntuación final combina:

```text
logit_final = logit_híbrido + alpha × z_error_anomalía
```

El parámetro `alpha` y el umbral se seleccionan con los datos de validación. Los valores candidatos de `alpha` son `0`, `0.1`, `0.25`, `0.5`, `1` y `2`.

---

## 🛡️ Evaluación sin fuga de datos

El proyecto intenta separar datos mediante una columna de grupo:

1. Usa `campaign`, `campaign_id`, `group` o `domain` si están disponibles.
2. Para correos, puede usar el remitente.
3. Para URL, puede usar el dominio.
4. Cuando no encuentra un grupo, genera uno por fila.

Después selecciona entre 160 particiones candidatas aquella que:

- Mantiene grupos disjuntos entre train, validation y test.
- Contiene ambas clases en cada partición.
- Se aproxima a las proporciones configuradas.
- Reduce el desequilibrio de clases entre particiones.

Esta estrategia reduce la fuga debida a campañas, dominios o remitentes relacionados.

---

## 📊 Artefactos generados

Al finalizar, el directorio de salida contiene:

### Métricas y análisis

| Artefacto | Contenido |
|---|---|
| `test_metrics.csv` | Métricas principales de prueba. |
| `test_metrics.json` | Métricas en formato JSON. |
| `ablation.csv` | Comparación entre variantes del modelo. |
| `robustness_tests.csv` | Métricas ante escenarios de estrés. |
| `error_analysis.csv` | Falsos positivos, falsos negativos y predicciones anómalas. |
| `split_manifest.csv` | Asignación de cada registro a train, validation o test. |
| `run_summary.json` | Configuración, tamaños y resumen de ejecución. |

### Calibración y entrenamiento

| Artefacto | Contenido |
|---|---|
| `threshold_sweep_validation.csv` | Barrido de umbrales en validación. |
| `anomaly_fusion_validation.csv` | Evaluación de los valores de `alpha`. |
| `neural_training_history.csv` | Pérdidas por época de la red neuronal. |
| `autoencoder_training_history.csv` | MSE de reconstrucción por época. |
| `pca_variance.csv` | Varianza explicada por componentes principales. |

### Visualizaciones

| Gráfico | Propósito |
|---|---|
| `confusion_matrix.png/pdf` | Errores y aciertos finales. |
| `precision_recall.png/pdf` | Curvas precisión-sensibilidad. |
| `threshold_calibration.png/pdf` | Efecto del umbral sobre las métricas. |
| `ablation.png/pdf` | Comparación de modelos. |
| `loss_curve.png/pdf` | Convergencia de entrenamiento. |
| `reconstruction_error.png/pdf` | Distribución de errores del autoencoder. |
| `probability_calibration.png/pdf` | Calibración de probabilidades predichas. |
| `pca_explained_variance.png/pdf` | Varianza explicada por PCA. |

---

## 🧪 Pruebas de robustez

El pipeline evalúa el modelo final en las siguientes variantes:

- Conversión de `https://` a `hxxps://` y puntos a `[.]`.
- Inserción de un subdominio adicional.
- Sustitución de términos urgentes por expresiones neutras.
- Adición de texto de alta presión a correos legítimos.

Los resultados se exportan en `robustness_tests.csv`.

---

## 📐 Ejemplo de arquitectura técnica

| Componente | Implementación |
|---|---|
| Lenguaje | Python |
| Características | TF-IDF, n-gramas y señales numéricas |
| Baselines | `LogisticRegression` |
| Red neuronal | PyTorch `HybridNetwork` |
| Anomalías | PyTorch `Autoencoder` |
| División | `GroupShuffleSplit` |
| Métricas | scikit-learn |
| Visualización | Matplotlib |
| Datos | pandas y NumPy |

---

## ⚠️ Consideraciones

> [!WARNING]
> Los datos sintéticos están diseñados para demostrar el pipeline. Los resultados obtenidos con esos datos no representan el rendimiento esperado sobre correos reales.

> [!IMPORTANT]
> Antes de un uso real, el modelo debería evaluarse con datos representativos, temporalmente separados y revisados por especialistas. También conviene incorporar controles adicionales contra deriva, ataques adversarios y sesgos del conjunto de datos.

---

## 🤝 Contribuciones

Las contribuciones son bienvenidas:

1. Haz un fork del proyecto.
2. Crea una rama descriptiva.
3. Implementa y documenta el cambio.
4. Ejecuta una prueba rápida.
5. Abre un pull request.

---

## 📄 Licencia

Este proyecto está distribuido bajo la licencia MIT. Consulta el archivo [`LICENSE`](./LICENSE) para conocer los términos completos.

---

<div align="center">

**Desarrollado para investigación defensiva, detección de amenazas y aprendizaje automático aplicado a ciberseguridad.**

</div>
