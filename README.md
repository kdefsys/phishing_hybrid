# Detector de phishing en correos electrónicos

Proyecto del curso de Inteligencia Artificial (UNI, Facultad de Ciencias, 2026).

Clasifica correos como **phishing** o **legítimos** a partir de su texto y de las URL que contienen. Parte de un enfoque clásico de NLP (limpieza de texto, TF-IDF y regresión logística) y lo compara con una red neuronal y un autoencoder para ver si aportan algo sobre ese punto de partida.

## Qué hace

1. **Carga los datos** desde uno o dos CSV (correos y/o URL). Si no se pasa ninguno, genera 600 correos sintéticos para probar el flujo.
2. **Limpia el texto**: quita HTML, reemplaza los enlaces por `URLTOKEN` y normaliza espacios.
3. **Divide los datos** en entrenamiento (60 %), validación (20 %) y prueba (20 %) sin mezclar correos de la misma campaña, remitente o dominio entre conjuntos. Así se evita que el modelo memorice campañas y el resultado de prueba salga inflado.
4. **Extrae características**, ajustadas solo con el conjunto de entrenamiento:
   - Texto: TF-IDF de palabras y pares de palabras, más 12 señales simples (longitud, mayúsculas, signos, palabras de urgencia).
   - URL: TF-IDF de n-gramas de 3 a 5 caracteres, más 19 señales (longitud, entropía, subdominios, IP, acortadores, punycode, imitación de marcas).
5. **Entrena cinco modelos**:
   - Regresión logística solo con texto, solo con URL y con ambos (modelos de referencia).
   - Red neuronal con una rama para el texto y otra para la URL.
   - La misma red combinada con un autoencoder entrenado solo con correos legítimos, cuyo error de reconstrucción se usa como señal de anomalía.
6. **Elige el umbral de decisión** de cada modelo con el conjunto de validación (el que maximiza F1).
7. **Evalúa en prueba** con precisión, sensibilidad (recall), F1, ROC-AUC y PR-AUC, y repite la evaluación con correos modificados (URL ofuscadas, subdominios añadidos, palabras de urgencia reemplazadas) para medir la robustez.

## Estructura

| Archivo | Contenido |
| --- | --- |
| `config.py` | Hiperparámetros y modo rápido (`--quick`). |
| `data.py` | Lectura de CSV, limpieza, datos sintéticos y división por grupos. |
| `features.py` | TF-IDF y señales numéricas de texto y URL. |
| `models.py` | Regresión logística, red neuronal y autoencoder. |
| `evaluation.py` | Selección de umbral, métricas y gráficas. |
| `run.py` | Ejecuta el experimento completo y guarda los resultados. |

## Instalación

Requiere Python 3.10 o superior.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install numpy pandas scipy scikit-learn torch matplotlib
```

## Ejecución

Los comandos se lanzan desde la carpeta que **contiene** a `phishing_hybrid`, porque el proyecto se ejecuta como paquete.

```powershell
# Prueba rápida con datos sintéticos
python -m phishing_hybrid.run --quick --output-dir artifacts

# Con datos propios
python -m phishing_hybrid.run --emails-csv datos/correos.csv --urls-csv datos/url.csv --output-dir artifacts
```

| Opción | Valor por defecto | Descripción |
| --- | --- | --- |
| `--emails-csv` | ninguno | CSV de correos. |
| `--urls-csv` | ninguno | CSV de URL. |
| `--output-dir` | `artifacts` | Carpeta de resultados. |
| `--seed` | `42` | Semilla para reproducir resultados. |
| `--quick` | desactivado | Menos épocas y vocabularios más pequeños. |
| `--test-size` | `0.20` | Proporción para prueba. |
| `--validation-size` | `0.20` | Proporción para validación. |

## Formato de los datos

El CSV necesita una columna de etiqueta (`label`, `target`, `class`, `is_phishing` o `phishing`) con valores como `1`/`0` o `phishing`/`legitimate`, al menos 30 filas y ejemplos de ambas clases.

Columnas opcionales que el programa reconoce:

- Asunto: `subject`, `title`, `asunto`
- Cuerpo: `body`, `text`, `content`, `message`, `email`, `cuerpo`
- URL: `url`, `link`, `href`, `website`
- Remitente: `sender`, `from`, `from_email`, `remitente`
- Grupo para la división: `campaign`, `campaign_id`, `group`, `domain`

```csv
subject,body,sender,campaign,label
"Actualización de cuenta","Verifique su cuenta inmediatamente","alerts@example.com","campaign-01",phishing
"Resumen semanal","Consulte el resumen del equipo","team@example.com","campaign-02",legitimate
```

## Resultados que genera

En la carpeta de salida quedan, entre otros:

- `test_metrics.csv`: métricas de los cinco modelos en prueba.
- `robustness_tests.csv`: métricas con los correos modificados.
- `error_analysis.csv`: falsos positivos y falsos negativos.
- `split_manifest.csv`: a qué conjunto fue cada registro.
- Gráficas en PNG y PDF: matriz de confusión, curvas precisión-sensibilidad, curva de pérdida, calibración del umbral, comparación de modelos y error de reconstrucción.

## Limitaciones

- Los datos sintéticos son plantillas fáciles de separar: sirven para comprobar que el programa funciona, no para medir el rendimiento real. Las métricas con esos datos salen cercanas a 1.0.
- El programa entrena y evalúa, pero no guarda el modelo ni clasifica correos nuevos uno a uno.
- No hay un `requirements.txt` con versiones fijas.

## Licencia

MIT. Ver [`LICENSE`](./LICENSE).
