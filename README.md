# Segmentación de textos largos para inferencia con LLM mediante programación dinámica

Código y datos de la tesis de licenciatura «Optimización de la inferencia segmentada en Modelos de Lenguaje Largo (LLM) mediante programación dinámica» (Carrera de Informática, UMSA, 2026).

Cuando un documento no cabe en la ventana de contexto de un modelo de lenguaje, hay que dividirlo en segmentos y procesar cada uno con una llamada. Este proyecto elige los cortes con programación dinámica (DP): minimiza un costo de inferencia calibrado con la latencia medida de un modelo local y, entre las particiones de igual costo, prefiere cortar donde cambia el tema.

## Modelo de costo

El costo de un segmento de *t* tokens se calibró midiendo la latencia de `gemma2:2b` en Ollama, con un prefijo único por llamada para que la caché de prompts no altere la medición (`experiments/latency_calibration.py`, `outputs/latency_calibration.json`):

```
costo(t) = 774 ms + 0,874 ms·t + 2,9·10⁻⁵ ms·t²  (por segmento)
         + 100 ms × similitud entre los bloques de 4 oraciones a cada lado del corte  (por corte)
```

- El costo fijo por llamada domina por debajo de unos 900 tokens. El término cuadrático es estadísticamente significativo, pero aporta menos del 2 % de la latencia hasta 1 000 tokens.
- El peso de coherencia (100 ms) se eligió solo con los documentos de desarrollo (`experiments/coherence_weight_selection.py`).
- La formulación original de la tesis (costo ∝ t², `QuadraticCost`) se conserva como comparador (DP-t²).

El DP es exacto. Su tiempo crece con *n · w*, donde *n* es el número de oraciones y *w* el número de inicios de segmento que caben en `lmax`. Las pruebas de `tests/test_dp_optimality.py` lo comparan con la búsqueda exhaustiva.

## Resultados vigentes

Conjunto B de evaluación: 12 documentos de unos 9 000 tokens, con `lmax` de 1 000, 2 000 y 3 000 tokens (`outputs/benchmark_long_eval.json`, `outputs/inference_efficiency_long_eval.json`, `outputs/statistical_results.json`). La latencia es la medida con `gemma2:2b`: media entre documentos de la mediana de 5 repeticiones.

| Método | Llamadas (lmax 1000/2000/3000) | Latencia medida, s (lmax 1000/2000/3000) | Pk medio |
|---|---|---|---|
| DP calibrado | 9,33 / 4,83 / 3,25 | 15,9 / 12,8 / 11,6 | 0,443 |
| DP sin término de coherencia | 9,33 / 4,83 / 3,25 | — | 0,474 |
| Baseline voraz | 9,33 / 4,83 / 3,25 | 16,1 / 12,9 / 11,9 | 0,450 |
| DP-t² (formulación original) | 231,4 | 131,9 | 0,542 |

- **H2 (coherencia).** El término de coherencia acerca los cortes a las fronteras de sección: Pk 0,443 frente a 0,474 (Wilcoxon unilateral, p = 0,021).
- **Frente al Baseline** no hay diferencia de calidad (p Holm = 0,93). El DP calibrado iguala su número de llamadas, que ya es el mínimo.
- **H1 (eficiencia), con latencia medida.** El DP calibrado usa el mínimo de llamadas y su latencia no supera a la del Baseline en más de un 5 % (razón geométrica 0,990 / 1,000 / 0,976; cota superior del 95 % 1,012 / 1,035 / 0,999). Frente a la formulación t² (231 llamadas por documento) la latencia es entre 8 y 11 veces menor en los 12 documentos (Wilcoxon, p Holm = 0,0007).
- **Validación del modelo de costo** (`outputs/cost_model_validation.json`). Sobre B-evaluación, la latencia predicha explica la medida por llamada con R² = 0,877 (criterio ≥ 0,7; la formulación t², 0,829) y ordena los métodos igual que la medición (τ de Kendall 0,82). Subestima las llamadas largas: pendiente 1,27 entre medida y predicha.
- El DP sin término de coherencia produce las mismas llamadas que el DP calibrado y no se midió por separado.

## Datos

| Conjunto | Archivo | Contenido | Origen | Uso |
|---|---|---|---|---|
| A, control | `data/corpus.json` | 20 textos breves (7 a 17 oraciones) | El autor los generó con un asistente conversacional de inteligencia artificial (ChatGPT); no se conservan las instrucciones | Calibración y control. No tiene fronteras anotadas |
| B, largo | `data/corpus_long.json` | 15 documentos (3 de desarrollo, 12 de evaluación) con secciones | `gemma2:2b` a partir de un esquema fijo; parámetros, semilla y prompts en `data/corpus_long_generation.json` | Elección del peso (desarrollo) y contraste de hipótesis (evaluación) |
| C, real | `data/corpus_real.json` | 3 artículos de Wikipedia en español | URL y revisión en el campo `source` de cada documento; CC BY-SA 4.0 | Validación externa, descriptiva |

Los conjuntos B y C están congelados: `src/segmentation/config.py` guarda su SHA-256 y los scripts se niegan a ejecutarse si el archivo cambió. Los conteos de tokens de Gemma se guardan en `data/token_counts.json`, así que los resultados deterministas se reproducen sin Ollama.

## Instalación y pruebas

Requisitos: Python 3.13 y [uv](https://docs.astral.sh/uv/). El modelo de spaCy en español (`es_core_news_sm`) se instala con las dependencias.

```bash
uv sync --frozen
uv run pytest
```

Las pruebas no necesitan Ollama. La primera ejecución descarga el modelo de embeddings `paraphrase-multilingual-MiniLM-L12-v2`, con la revisión fijada en `config.py`.

## Reproducir los resultados

```bash
uv run python experiments/reproduce.py
```

Regenera en orden los benchmarks de A, B y C, la elección del peso de coherencia, el análisis estadístico, la sensibilidad, la complejidad, los estudios de caso, la caracterización de los corpus, la ablación del tokenizador (Gemma frente a `o200k_base`) y las figuras de `outputs/figures/tesis/`. Se detiene si un paso falla. Cada JSON registra la fecha, el commit y si el árbol tenía cambios sin confirmar.

Si existe `outputs/inference_efficiency_long_eval.json`, el análisis contrasta H1 con la latencia medida y añade la validación del modelo de costo (`experiments/cost_validation.py`).

### Pasos que necesitan Ollama

Instale [Ollama](https://ollama.com), descargue el modelo (`ollama pull gemma2:2b`) y deje el equipo libre durante la medición. `OLLAMA_HOST` indica otro servidor si no se usa el local.

```bash
uv run python experiments/reproduce.py --with-ollama
```

Esto añade una sesión de calibración (en `outputs/latency_calibration_reproduccion.json`; no sustituye a la oficial) y la latencia por método de los tres conjuntos. Si se interrumpe, `inference_efficiency.py` continúa donde quedó.

## Aplicación de demostración

```bash
uv run streamlit run app.py
```

La aplicación usa el mismo código que los experimentos (`methods.segment_all` y `describe_spans`), con los parámetros de `config.py`, así que sus cifras para un documento del corpus coinciden con las de `outputs/`. Tiene cuatro pestañas:

| Pestaña | Qué muestra | Relación con la tesis |
|---|---|---|
| Segmentación | Llamadas, tokens repetidos, latencia predicha, costo calibrado, segmentos fuera de `lmin`–`lmax` (el DP nunca los tiene; las heurísticas, con parámetros extremos, sí), similitud en los cortes y, en B y C, Pk, WindowDiff y F1 frente a las fronteras de sección. Un gráfico con las llamadas de cada método sobre el documento y el texto dividido en llamadas | Tabla 7 (métodos), capítulo V |
| Costo y llamadas | La función de costo con los coeficientes de `outputs/latency_calibration.json` y el costo por número de llamadas (DP 2D), desglosado por componente | Ecuación 4 y Figura 1 |
| Medición real | Envía los segmentos de los métodos elegidos a `gemma2:2b` con un prefijo único por llamada y compara la latencia medida con la predicha | Sección 5.3 (una repetición, no cinco) |
| Resultados de la tesis | H1, H2 y la validación del modelo de costo leídos de `outputs/statistical_results.json` y `outputs/cost_model_validation.json`, y las 12 figuras de `outputs/figures/tesis/` | Secciones 5.3 a 5.7 |

- **Documentos.** Los 20 textos de A, los 15 de B y los 3 de C, o un texto propio (escrito o cargado como `.txt` en UTF-8, Windows-1252 o Latin-1; hasta 200 000 caracteres y 1 000 oraciones). Al cambiar de conjunto, `lmax` vuelve al valor de la tesis: 150 en A y 1 000 en B y C.
- **Parámetros.** `lmax`, `lmin` y el peso de coherencia λ (100 ms por defecto; con 0, el DP calibrado coincide con el DP sin coherencia). Los demás quedan fijos como en la tesis: bloques de 4 oraciones, solapamiento de la ventana deslizante del 20 % de `lmax`, TextTiling con ventana 2 y una pasada de suavizado, y el DP-t² con λ = 0,5 y Cf = 2 000.
- **Métodos.** Los ocho de la Tabla 7 de la tesis. Por defecto: DP calibrado, DP sin coherencia, DP-t², Baseline, ventana deslizante y TextTiling.
- **Ollama.** Los textos de los corpus no lo necesitan, porque sus conteos de tokens de Gemma están en `data/token_counts.json`. Un texto propio sí, para contar tokens con Gemma. Si Ollama no responde, la aplicación lo avisa y cuenta con `o200k_base`. Los conteos nuevos se añaden a `data/token_counts.json`. La medición real exige Ollama con `gemma2:2b` y se desactiva si superaría 15 minutos.
- **Errores de entrada.** Un texto vacío, una oración más larga que `lmax`, un texto con menos tokens que `lmin` o uno demasiado largo se explican con un mensaje y una sugerencia. Un método que no admite los parámetros se indica sin detener a los demás.

## Línea de comandos

```bash
uv run python main.py --text "Texto a segmentar…" segment --method dp
uv run python main.py --text "Texto a segmentar…" report
```

La CLI usa el costo calibrado por defecto, y `--fixed-cost` activa la formulación original. Como la interfaz, cuenta los tokens de un texto propio con `gemma2:2b` en Ollama. Sin Ollama, `SEGMENTATION_TOKENIZER_MODEL=gpt-4o` usa `o200k_base`; los segmentos cambian ligeramente porque el costo está calibrado en tokens de Gemma.

## Estructura

| Ruta | Contenido |
|---|---|
| `app.py` | Aplicación de demostración (Streamlit) |
| `main.py` | Línea de comandos |
| `src/segmentation/cost.py` | Modelos de costo calibrado y cuadrático |
| `src/segmentation/dp.py` | DP 1D y DP por número de segmentos, con desglose del costo |
| `src/segmentation/methods.py` | Registro de los métodos comparados y resumen de cada partición |
| `src/segmentation/baseline.py`, `sliding_window.py`, `texttiling.py`, `granularity.py` | Comparadores |
| `src/segmentation/overlap.py` | Variante con solapamiento (sección 3.5 de la tesis; no entra en los resultados) |
| `src/segmentation/preprocess.py`, `splitter.py`, `tokenizer.py`, `embeddings.py` | Oraciones, tokens y similitudes |
| `src/segmentation/segmentation_metrics.py`, `metrics.py` | Pk, WindowDiff, F1 con tolerancia y coherencia |
| `src/segmentation/corpus.py`, `calibration.py`, `llm_client.py`, `provenance.py` | Corpus y fronteras de referencia, calibración, cliente de Ollama y procedencia de los resultados |
| `src/segmentation/config.py` | Parámetros únicos y hashes de los corpus congelados |
| `experiments/` | Calibración, benchmarks, estadística, análisis y figuras (`reproduce.py` los encadena) |
| `outputs/` | Resultados en JSON y figuras de la tesis |
| `data/` | Corpus A, B y C, y conteos de tokens de Gemma |
| `tests/` | Pruebas unitarias, de integración y de optimalidad (`uv run pytest`) |

## Licencia

Código bajo licencia MIT (`LICENSE`). Los textos de `data/corpus_real.json` proceden de Wikipedia y se distribuyen bajo CC BY-SA 4.0.
