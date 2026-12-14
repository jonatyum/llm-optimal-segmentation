import os
import warnings

warnings.filterwarnings("ignore")
for _name, _value in {
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "TRANSFORMERS_VERBOSITY": "error",
}.items():
    os.environ.setdefault(_name, _value)

import hashlib
import html
import json
import random
from dataclasses import replace
from urllib.parse import urlparse

import httpx
import plotly.graph_objects as go
import streamlit as st

from src.segmentation import config
from src.segmentation.corpus import load_corpus, prepare_document
from src.segmentation.cost import QuadraticCost, default_cost_model, partition_breakdown
from src.segmentation.dp import default_max_k, solve_partition_by_k, spans_from_cuts
from src.segmentation.llm_client import default_options, is_local_server, run_inference
from src.segmentation.methods import (
    BASELINE,
    DP_CALIBRATED,
    DP_NO_COHERENCE,
    DP_QUADRATIC,
    METHOD_LABELS,
    SENTENCES,
    SLIDING_WINDOW,
    TEXTTILING,
    UNIFORM,
    describe_spans,
    segment_all,
)
from src.segmentation.preprocess import prepare_sentences
from src.segmentation.segmentation_metrics import boundaries_from_cuts, cut_agreement, pk, window_diff
from src.segmentation.splitter import split_sentences

OWN_TEXT = "own"
SOURCES = {
    "A": {"label": "Conjunto A · 20 textos de control", "path": config.CORPUS_CONTROL_PATH, "lmax": config.LMAX},
    "B": {"label": "Conjunto B · documentos largos", "path": config.CORPUS_LONG_PATH, "lmax": config.LMAX_LONG[0]},
    "C": {"label": "Conjunto C · artículos de Wikipedia", "path": config.CORPUS_REAL_PATH, "lmax": config.LMAX_LONG[0]},
    OWN_TEXT: {"label": "Texto propio", "path": None, "lmax": config.LMAX},
}
LMIN_OPTIONS = [10, 20, 30, 50]
LMAX_OPTIONS = [100, 150, 200, 300, 500, 1000, 1500, 2000, 3000]
WEIGHT_OPTIONS = [0, 25, 50, 100, 200, 400, 800, 1600]
TOKENIZERS = {
    "gemma2:2b": "Gemma (gemma2:2b), el de la tesis",
    "gpt-4o": "o200k_base, sin Ollama (aproximado)",
}
METHOD_ORDER = [DP_CALIBRATED, DP_NO_COHERENCE, DP_QUADRATIC, BASELINE, SLIDING_WINDOW, TEXTTILING,
                SENTENCES, UNIFORM]
DEFAULT_METHODS = [DP_CALIBRATED, DP_NO_COHERENCE, DP_QUADRATIC, BASELINE, SLIDING_WINDOW, TEXTTILING]
METHOD_HELP = {
    DP_CALIBRATED: "Programación dinámica con el costo calibrado y el término de coherencia.",
    DP_NO_COHERENCE: "El mismo DP con peso de coherencia 0: corta donde sea, con el mínimo de llamadas.",
    DP_QUADRATIC: "Formulación original: costo t²·[1 + λ(1 − coherencia)] + Cf. Produce muchos segmentos cortos.",
    BASELINE: "Llenado voraz hasta lmax, corrigiendo el último segmento si queda corto.",
    SLIDING_WINDOW: "Ventanas de hasta lmax tokens que repiten el final de la anterior (20 % de lmax).",
    TEXTTILING: "Corta en los valles de similitud entre bloques de oraciones (Hearst, 1997).",
    SENTENCES: "Agrupa oraciones solo hasta alcanzar lmin.",
    UNIFORM: "Mismo número de segmentos que el DP calibrado, con longitudes lo más iguales posible.",
}
METHOD_COLORS = {
    DP_CALIBRATED: ("#1d4ed8", "#60a5fa"),
    DP_NO_COHERENCE: ("#0f766e", "#5eead4"),
    DP_QUADRATIC: ("#b91c1c", "#fca5a5"),
    BASELINE: ("#b45309", "#fcd34d"),
    SLIDING_WINDOW: ("#047857", "#6ee7b7"),
    TEXTTILING: ("#6d28d9", "#c4b5fd"),
    SENTENCES: ("#475569", "#cbd5e1"),
    UNIFORM: ("#be185d", "#f9a8d4"),
}
COMPONENT_LABELS = {"fixed": "Costo fijo por llamada", "linear": "Lectura (lineal)",
                    "quadratic": "Lectura (cuadrático)", "coherence": "Coherencia en los cortes"}
COMPONENT_COLORS = {"fixed": "#1d4ed8", "linear": "#60a5fa", "quadratic": "#93c5fd", "coherence": "#f59e0b"}
MAX_CHARACTERS = 200_000
MAX_SENTENCES = 1_000
MAX_MEASUREMENT_MINUTES = 15
CURVE_EXTRA_SEGMENTS = 25
FIGURES = [
    ("costo_por_k", "Figura 1. Costo total frente al número de segmentos k (DP 2D), con el costo calibrado"),
    ("latencia_vs_longitud", "Figura 2. Latencia por llamada según la longitud del segmento"),
    ("seleccion_peso_coherencia", "Figura 3. Elección del peso de coherencia en B-desarrollo"),
    ("llamadas_por_metodo", "Figura 4. Llamadas al modelo por método y lmax en B-evaluación"),
    ("latencia_medida_por_metodo", "Figura 5. Latencia medida por método en B-evaluación"),
    ("latencia_predicha_vs_medida", "Figura 6. Latencia predicha frente a latencia medida por llamada"),
    ("latencia_predicha_vs_lmax", "Figura 7. Latencia predicha según lmax en B-evaluación"),
    ("pk_por_metodo", "Figura 8. Pk por método y lmax en B-evaluación"),
    ("diferencia_pk_por_documento", "Figura 9. Efecto del término de coherencia por documento en B-evaluación"),
    ("complejidad_nucleo", "Figura 10. Tiempo del núcleo del DP según el número de oraciones"),
    ("sensibilidad_peso_coherencia", "Figura 11. Sensibilidad al peso de coherencia en B-evaluación"),
    ("latencia_vs_pk_por_lmax", "Figura 12. Latencia medida frente a calidad de cortes según lmax en B-evaluación"),
]
DEFAULT_OWN_TEXT = (
    "Los modelos de lenguaje tienen una ventana de contexto finita. Cuando un documento no cabe en ella, "
    "hay que dividirlo en segmentos y procesar cada uno con una llamada al modelo. Cada llamada tiene un "
    "costo fijo, sobre todo por generar la respuesta, y un costo que crece con los tokens leídos.\n\n"
    "Por eso conviene hacer pocas llamadas. Con el costo calibrado, el número mínimo de segmentos que "
    "respeta el límite de tokens es también el más barato. Pero hay muchas formas de repartir el texto "
    "en ese número de segmentos.\n\n"
    "La programación dinámica elige, entre todas esas particiones, la que corta donde cambia el tema. "
    "Para medirlo compara los bloques de oraciones a cada lado de cada corte posible con embeddings. "
    "Un corte entre bloques muy parecidos se penaliza; un corte entre bloques distintos casi no cuesta.\n\n"
    "El algoritmo es exacto: garantiza la partición de costo mínimo. Su tiempo crece con el número de "
    "oraciones por el número de inicios de segmento que caben en la ventana, así que es rápido incluso "
    "con documentos largos."
)


class InputProblem(Exception):
    pass


def number(value, decimals=0):
    if value is None:
        return "—"
    text = f"{value:,.{decimals}f}"
    return text.replace(",", " ").replace(".", ",")


def seconds(milliseconds):
    return number(milliseconds / 1000, 1)


def mean(values):
    values = list(values or [])
    return sum(values) / len(values) if values else None


def keep_valid(key, options):
    if key in st.session_state:
        current = st.session_state[key]
        if isinstance(current, list):
            st.session_state[key] = [value for value in current if value in options]
        elif current not in options:
            del st.session_state[key]


def read_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def corpus_documents(path):
    return load_corpus(path)


def document_label(source, document):
    if source == "A":
        return document["title"]
    split = {"dev": "desarrollo", "eval": "evaluación"}.get(document.get("split"), document.get("split") or "")
    tokens = number(document.get("gemma_tokens"))
    return f"{document['title']} · {split} · {tokens} tokens" if split else f"{document['title']} · {tokens} tokens"


@st.cache_data(ttl=15, show_spinner=False)
def ollama_status():
    if not is_local_server():
        return False, "OLLAMA_HOST apunta a un servidor remoto; la aplicación solo usa Ollama local."
    host = os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434"
    parsed = urlparse(host if "//" in host else f"http://{host}")
    hostname = parsed.hostname or "127.0.0.1"
    if hostname == "0.0.0.0":
        hostname = "127.0.0.1"
    if ":" in hostname:
        hostname = f"[{hostname}]"
    try:
        port = parsed.port or 11434
        response = httpx.get(f"{parsed.scheme or 'http'}://{hostname}:{port}/api/tags", timeout=2.0)
        models = {model.get("name", "") for model in response.json().get("models", [])}
    except Exception:
        return False, "Ollama no responde. Ábrelo (o ejecuta `ollama serve`) y vuelve a intentarlo."
    if not any(name.split(":latest")[0] == config.LLM_MODEL for name in models):
        return False, f"Ollama está activo, pero falta el modelo: ejecuta `ollama pull {config.LLM_MODEL}`."
    return True, f"Ollama activo con {config.LLM_MODEL}."


@st.cache_data(show_spinner=False, max_entries=48)
def prepared_corpus_document(path, document_id, tokenizer):
    document = next(item for item in corpus_documents(path) if item["id"] == document_id)
    prepared_document = prepare_document(document, model=tokenizer)
    return prepared_document.prepared, prepared_document.section_cuts


@st.cache_data(show_spinner=False, max_entries=16)
def prepared_own_text(text, tokenizer):
    if len(text) > MAX_CHARACTERS:
        raise InputProblem(f"El texto tiene {number(len(text))} caracteres; el máximo de la aplicación es "
                           f"{number(MAX_CHARACTERS)}. Usa una parte del documento.")
    sentences = split_sentences(text)
    if not sentences:
        raise InputProblem("El texto está vacío o no tiene oraciones. Escribe o carga un texto.")
    if len(sentences) > MAX_SENTENCES:
        raise InputProblem(f"El texto tiene {number(len(sentences))} oraciones; el máximo de la aplicación es "
                           f"{number(MAX_SENTENCES)}. Usa una parte del documento.")
    return prepare_sentences(sentences, model=tokenizer)


def check_limits(prepared, lmin, lmax):
    longest = max(prepared.token_lens)
    if longest > lmax:
        position = prepared.token_lens.index(longest) + 1
        larger = [option for option in LMAX_OPTIONS if option >= longest]
        advice = f"Sube lmax a {number(larger[0])} o más" if larger else "Divide esa oración"
        raise InputProblem(f"La oración {position} tiene {number(longest)} tokens y no cabe en lmax = "
                           f"{number(lmax)}: ningún método puede enviarla en una sola llamada. {advice}.")
    if prepared.total_tokens < lmin:
        raise InputProblem(f"El texto tiene {number(prepared.total_tokens)} tokens, menos que lmin = {lmin}: "
                           "no hace falta segmentarlo. Baja lmin o usa un texto más largo.")


def boundary_scores(cuts, section_cuts, num_sentences):
    if not section_cuts or num_sentences < 2:
        return None
    reference = boundaries_from_cuts(section_cuts, num_sentences)
    hypothesis = boundaries_from_cuts(cuts, num_sentences)
    return {
        "pk": pk(reference, hypothesis),
        "window_diff": window_diff(reference, hypothesis),
        "f1_tolerance_2": cut_agreement(cuts, section_cuts, 2)["f1"],
    }


def outside_limits(token_counts, lmin, lmax, method):
    lower = 0 if method == SLIDING_WINDOW else lmin
    return [tokens for tokens in token_counts if tokens > lmax or tokens < lower]


def limits_label(summary):
    outside = summary["outside_limits"]
    if not outside:
        return "0"
    return f"{len(outside)} ({', '.join(number(tokens) for tokens in outside[:3])}{'…' if len(outside) > 3 else ''})"


def calibrated_model(weight):
    return replace(default_cost_model(), coherence_weight_ms=float(weight))


@st.cache_data(show_spinner=False, max_entries=64)
def analyze(key, _prepared, section_cuts, lmin, lmax, weight, methods):
    cost_model = calibrated_model(weight)
    quadratic_model = QuadraticCost()
    results = {}
    failures = {}
    for method in methods:
        try:
            spans = segment_all(_prepared, lmin, lmax, cost_model, quadratic_model, methods=(method,))[method]
        except ValueError as error:
            failures[method] = str(error)
            continue
        summary = describe_spans(_prepared, spans, cost_model, quadratic_model)
        summary["outside_limits"] = outside_limits(summary["token_counts"], lmin, lmax, method)
        summary["boundaries"] = boundary_scores(summary["cuts"], section_cuts, _prepared.num_sentences)
        results[method] = summary
    return results, failures


@st.cache_data(show_spinner=False, max_entries=32)
def cost_curve(key, _prepared, lmin, lmax, weight, optimal_k):
    cost_model = calibrated_model(weight)
    max_k = min(default_max_k(_prepared, lmin), optimal_k + CURVE_EXTRA_SEGMENTS)
    cost_by_k, cuts_by_k = solve_partition_by_k(_prepared, lmin, lmax, cost_model, max_k)
    return [(k, cost_by_k[k], partition_breakdown(_prepared, spans_from_cuts(cuts_by_k[k]), cost_model))
            for k in sorted(cost_by_k)]


def text_key(text):
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def decode_upload(raw):
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def reset_lmax():
    st.session_state["lmax"] = SOURCES[st.session_state["source"]]["lmax"]
    st.session_state.pop("measurement", None)


def sidebar():
    with st.sidebar:
        st.header("1 · Documento")
        source = st.selectbox("Origen", list(SOURCES), format_func=lambda key: SOURCES[key]["label"],
                              key="source", on_change=reset_lmax)
        document = None
        if source != OWN_TEXT:
            documents = {item["id"]: item for item in corpus_documents(SOURCES[source]["path"])}
            keep_valid(f"document_{source}", list(documents))
            document_id = st.selectbox("Documento", list(documents),
                                       format_func=lambda item: document_label(source, documents[item]),
                                       key=f"document_{source}")
            document = documents[document_id]
        st.header("2 · Parámetros")
        if "lmax" not in st.session_state:
            st.session_state["lmax"] = SOURCES[source]["lmax"]
        lmax = st.select_slider("lmax · tokens máximos por llamada", LMAX_OPTIONS, key="lmax",
                                help="Tamaño de la ventana disponible. La tesis usa 150 en A y 1 000, 2 000 y "
                                     "3 000 en B y C.")
        lmin = st.select_slider("lmin · tokens mínimos por segmento", LMIN_OPTIONS, value=config.LMIN,
                                help="Evita segmentos demasiado cortos. Valor de la tesis: 20.")
        weight = st.select_slider("Peso de coherencia λ (ms)", WEIGHT_OPTIONS, value=int(config.COHERENCE_WEIGHT_MS),
                                  help="Cuánta latencia se acepta pagar por mover un corte a un lugar donde cambia "
                                       "el tema. Valor elegido en B-desarrollo: 100 ms. Con 0, el DP calibrado "
                                       "coincide con el DP sin coherencia.")
        tokenizer = st.radio("Tokenizador", list(TOKENIZERS), format_func=TOKENIZERS.get,
                             help="El costo está calibrado en tokens de Gemma. Los textos de los corpus ya tienen "
                                  "sus conteos guardados; un texto propio necesita Ollama para contarlos.")
        st.header("3 · Métodos")
        methods = st.multiselect("Métodos que se comparan", METHOD_ORDER, default=DEFAULT_METHODS,
                                 format_func=METHOD_LABELS.get,
                                 help="El DP calibrado se calcula siempre: es la referencia de la comparación.")
        st.caption("Fijos como en la tesis: bloques de coherencia de 4 oraciones; solapamiento de la ventana "
                   "deslizante, 20 % de lmax; TextTiling con ventana 2 y una pasada de suavizado; DP-t² con "
                   "λ = 0,5 y Cf = 2 000.")
    selected = [DP_CALIBRATED] + [method for method in METHOD_ORDER if method in methods and method != DP_CALIBRATED]
    return source, document, lmin, lmax, weight, tokenizer, tuple(selected)


def own_text_input():
    st.session_state.setdefault("own_text", DEFAULT_OWN_TEXT)
    uploaded = st.file_uploader("Cargar un archivo .txt", type=["txt"],
                                help=f"Hasta {number(MAX_CHARACTERS)} caracteres y {number(MAX_SENTENCES)} oraciones.")
    if uploaded is not None:
        raw = uploaded.getvalue()
        signature = (uploaded.name, len(raw), hashlib.sha256(raw).hexdigest())
        if st.session_state.get("upload_signature") != signature:
            st.session_state["upload_signature"] = signature
            st.session_state["own_text"] = decode_upload(raw).strip()
    st.text_area("Texto a segmentar", key="own_text", height=200)
    return st.session_state["own_text"]


def load_document(source, document, own_text, tokenizer):
    if source == OWN_TEXT:
        return prepared_own_text(own_text, tokenizer), [], f"own:{text_key(own_text)}:{tokenizer}"
    prepared, section_cuts = prepared_corpus_document(SOURCES[source]["path"], document["id"], tokenizer)
    return prepared, section_cuts, f"{source}:{document['id']}:{tokenizer}"


def friendly_error(error):
    message = str(error)
    if "No valid segmentation" in message or "No existe" in message:
        return ("No existe una partición que cumpla lmin y lmax con este texto. Baja lmin o sube lmax.")
    if "No sentences" in message:
        return "El texto está vacío o no tiene oraciones. Escribe o carga un texto."
    return message


def summary_cards(results, section_cuts):
    dp = results[DP_CALIBRATED]
    columns = st.columns(4)
    columns[0].metric("Llamadas del DP calibrado", number(dp["num_calls"]), border=True,
                      help="Número de segmentos: cada uno es una llamada al modelo.")
    baseline = results.get(BASELINE)
    if baseline:
        change = (dp["predicted_latency_ms"] / baseline["predicted_latency_ms"] - 1) * 100
        same = abs(change) < 0.05
        columns[1].metric("Latencia predicha del DP", f"{seconds(dp['predicted_latency_ms'])} s",
                          delta="igual que el Baseline" if same else f"{number(change, 1)} % frente al Baseline",
                          delta_color="off" if same else "inverse", delta_arrow="off" if same else "auto",
                          border=True,
                          help="Con el modelo de costo calibrado; la medición real está en la pestaña «Medición real».")
    else:
        columns[1].metric("Latencia predicha del DP", f"{seconds(dp['predicted_latency_ms'])} s", border=True)
    quadratic = results.get(DP_QUADRATIC)
    if quadratic:
        ratio = quadratic["predicted_latency_ms"] / dp["predicted_latency_ms"]
        columns[2].metric("Latencia DP-t² / DP", f"{number(ratio, 1)} ×",
                          delta=f"{number(quadratic['num_calls'])} llamadas del DP-t²", delta_color="off",
                          delta_arrow="off", border=True,
                          help="Cuántas veces menor es la latencia predicha del DP calibrado que la de la "
                               "formulación original.")
    else:
        columns[2].metric("Latencia DP-t² / DP", "—", border=True, help="Activa el DP-t² en la barra lateral.")
    if dp["boundaries"]:
        no_coherence = results.get(DP_NO_COHERENCE)
        delta = None
        if no_coherence and no_coherence["boundaries"]:
            delta = f"{number(dp['boundaries']['pk'] - no_coherence['boundaries']['pk'], 3)} frente al DP sin coherencia"
        columns[3].metric("Pk del DP calibrado", number(dp["boundaries"]["pk"], 3), delta=delta,
                          delta_color="inverse", border=True,
                          help="Desacuerdo con las fronteras de sección del documento; menor es mejor.")
    else:
        columns[3].metric("Pk del DP calibrado", "—", border=True,
                          help="Solo los documentos de B y C tienen fronteras de sección para comparar.")


def results_table(results):
    rows = []
    for method, summary in results.items():
        boundaries = summary["boundaries"] or {}
        rows.append({
            "Método": METHOD_LABELS[method],
            "Llamadas": summary["num_calls"],
            "Repetidos": number(summary["repeated_tokens"]),
            "Latencia (s)": seconds(summary["predicted_latency_ms"]),
            "Costo (s)": seconds(summary["calibrated_cost_ms"]),
            "Fuera de límites": limits_label(summary),
            "Sim. cortes": number(summary["coherence"]["mean_cut_block_similarity"], 3),
            "Pk ↓": number(boundaries.get("pk"), 3),
            "WindowDiff ↓": number(boundaries.get("window_diff"), 3),
            "F1 ±2 ↑": number(boundaries.get("f1_tolerance_2"), 3),
        })
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Repetidos: tokens que se envían más de una vez (solapamiento). Latencia: latencia predicha, suma del "
               "costo fijo y la lectura de cada llamada. Costo: lo que minimiza el DP, la latencia predicha más la "
               "penalización de coherencia de los cortes. Fuera de límites: segmentos que no respetan lmin y lmax "
               "(entre paréntesis, sus tokens); el DP los respeta siempre, las heurísticas no lo garantizan. "
               "Sim. cortes: "
               "media de la similitud entre los bloques a cada lado; menor indica cortes en cambios de tema. Pk, "
               "WindowDiff y F1 comparan con las fronteras de sección (solo B y C).")


def segments_figure(prepared, results, section_cuts):
    figure = go.Figure()
    names = []
    for method, summary in results.items():
        label = METHOD_LABELS[method]
        names.append(label)
        dark, light = METHOD_COLORS[method]
        for index, (start, end) in enumerate(summary["spans"]):
            first = prepared.cumtok[start]
            tokens = prepared.cumtok[end] - first
            figure.add_trace(go.Bar(
                y=[label], x=[tokens], base=[first], orientation="h",
                marker_color=dark if index % 2 == 0 else light, marker_line_color="white", marker_line_width=1,
                opacity=0.9, showlegend=False,
                hovertemplate=(f"<b>{html.escape(label)}</b><br>Segmento {index + 1}<br>"
                               f"Oraciones {start + 1}–{end}<br>{number(tokens)} tokens<extra></extra>"),
            ))
    for cut in section_cuts:
        figure.add_vline(x=prepared.cumtok[cut], line_dash="dash", line_color="#111827", line_width=1)
    figure.update_layout(
        barmode="overlay", height=90 + 46 * len(names), margin=dict(t=30, b=40, l=10, r=10),
        xaxis_title="Posición en el documento (tokens)", plot_bgcolor="white",
        yaxis=dict(categoryorder="array", categoryarray=list(reversed(names))),
        title=dict(text="Cada barra es una llamada; las líneas discontinuas son las fronteras de sección",
                   font=dict(size=14)),
    )
    figure.update_xaxes(range=[0, prepared.total_tokens], gridcolor="#e5e7eb")
    return figure


def segments_html(prepared, spans, section_cuts, method):
    dark, light = METHOD_COLORS[method]
    section_starts = set(section_cuts)
    blocks = []
    for index, (start, end) in enumerate(spans):
        tokens = prepared.cumtok[end] - prepared.cumtok[start]
        parts = []
        for position in range(start, end):
            if position in section_starts:
                parts.append('<span style="display:inline-block;background:#111827;color:#fff;font-size:11px;'
                             'padding:0 6px;border-radius:4px;margin-right:4px">nueva sección</span>')
            parts.append(html.escape(prepared.sentences[position]))
        blocks.append(
            f'<div style="border-left:5px solid {dark if index % 2 == 0 else light};background:#f8fafc;'
            f'border-radius:6px;padding:8px 12px;margin-bottom:8px;color:#0f172a">'
            f'<div style="font-size:12px;font-weight:700;color:{dark};margin-bottom:4px">'
            f'Llamada {index + 1} · {number(tokens)} tokens · oraciones {start + 1}–{end}</div>'
            f'<div style="font-size:14px;line-height:1.6">{" ".join(parts)}</div></div>'
        )
    return "".join(blocks)


def downloads(source, document, lmin, lmax, weight, tokenizer, prepared, results):
    payload = {
        "documento": document["id"] if document else "texto_propio",
        "conjunto": source,
        "parametros": {"lmin": lmin, "lmax": lmax, "peso_coherencia_ms": weight, "tokenizador": tokenizer},
        "oraciones": prepared.num_sentences,
        "tokens": prepared.total_tokens,
        "metodos": {METHOD_LABELS[method]: summary for method, summary in results.items()},
    }
    dp_spans = results[DP_CALIBRATED]["spans"]
    segments_text = "\n\n".join(
        f"--- Llamada {index + 1} ({prepared.cumtok[end] - prepared.cumtok[start]} tokens) ---\n"
        + " ".join(prepared.sentences[start:end])
        for index, (start, end) in enumerate(dp_spans)
    )
    left, right = st.columns(2)
    left.download_button("Descargar resultados (.json)", json.dumps(payload, ensure_ascii=False, indent=2),
                         file_name="segmentacion.json", mime="application/json")
    right.download_button("Descargar segmentos del DP calibrado (.txt)", segments_text,
                          file_name="segmentos_dp.txt", mime="text/plain")


def segmentation_tab(source, document, lmin, lmax, weight, tokenizer, prepared, section_cuts, results, failures):
    info = f"{number(prepared.num_sentences)} oraciones · {number(prepared.total_tokens)} tokens"
    if section_cuts:
        info += f" · {len(section_cuts) + 1} secciones de referencia"
    st.caption(info)
    summary_cards(results, section_cuts)
    results_table(results)
    no_coherence = results.get(DP_NO_COHERENCE)
    if no_coherence and results[DP_CALIBRATED]["num_calls"] > no_coherence["num_calls"]:
        st.info(f"Con λ = {number(weight)} ms, evitar un corte entre bloques muy parecidos cuesta más que una "
                f"llamada extra (unos {number(calibrated_model(weight).fixed_ms)} ms), así que el DP calibrado usa "
                f"{results[DP_CALIBRATED]['num_calls']} llamadas en lugar del mínimo de {no_coherence['num_calls']}.")
    for method, message in failures.items():
        st.info(f"{METHOD_LABELS[method]} no se puede aplicar con estos parámetros: {friendly_error(message)}")
    st.plotly_chart(segments_figure(prepared, results, section_cuts), width="stretch")
    st.subheader("Texto dividido en llamadas")
    keep_valid("view_method", list(results))
    view = st.selectbox("Método", list(results), format_func=METHOD_LABELS.get, key="view_method",
                        help=METHOD_HELP[DP_CALIBRATED])
    st.caption(METHOD_HELP[view])
    st.html(segments_html(prepared, results[view]["spans"], section_cuts, view))
    downloads(source, document, lmin, lmax, weight, tokenizer, prepared, results)


def cost_tab(key, prepared, lmin, lmax, weight, results):
    cost_model = calibrated_model(weight)
    st.markdown("**Modelo de costo calibrado** (Ecuación 4 de la tesis), medido con gemma2:2b en Ollama:")
    st.latex(r"C=\sum_{i=1}^{k}\left(\alpha+\beta t_i+\gamma t_i^{2}\right)+\lambda\sum_{c}\mathrm{sim}(c)")
    st.markdown(
        f"- α = {number(cost_model.fixed_ms)} ms: costo fijo de cada llamada (sobre todo, generar la respuesta).\n"
        f"- β = {number(cost_model.per_token_ms, 3)} ms por token y γ = {number(cost_model.per_token_squared_ms * 1e5, 1)}·10⁻⁵ ms "
        "por token²: costo de leer el segmento.\n"
        f"- λ = {number(weight)} ms por unidad de similitud: penaliza cortar entre bloques de oraciones parecidos.\n"
        "- Como α domina, el mínimo está en el menor número de llamadas posible; dentro de ese número, el término "
        "de coherencia decide dónde cortar."
    )
    st.subheader("Costo por número de llamadas (DP 2D)")
    try:
        rows = cost_curve(key, prepared, lmin, lmax, weight, results[DP_CALIBRATED]["num_calls"])
    except ValueError as error:
        st.info(f"No se pudo calcular la curva: {friendly_error(error)}")
        return
    figure = go.Figure()
    ks = [k for k, _, _ in rows]
    for component, label in COMPONENT_LABELS.items():
        values = [breakdown.get(component, 0.0) / 1000 for _, _, breakdown in rows]
        if any(values):
            figure.add_trace(go.Bar(x=ks, y=values, name=label, marker_color=COMPONENT_COLORS[component],
                                    hovertemplate=f"k = %{{x}}<br>{label}: %{{y:.1f}} s<extra></extra>"))
    best_k, best_cost, _ = min(rows, key=lambda row: row[1])
    figure.add_trace(go.Scatter(x=[best_k], y=[best_cost / 1000], mode="markers+text", name="Mínimo",
                                text=[f"k = {best_k}"], textposition="top center",
                                marker=dict(size=13, color="#dc2626", symbol="diamond")))
    figure.update_layout(barmode="stack", height=420, xaxis_title="k (número de llamadas)",
                         yaxis_title="Costo calibrado (s)", plot_bgcolor="white", legend=dict(orientation="h", y=-0.25),
                         margin=dict(t=20, b=10, l=10, r=10))
    figure.update_yaxes(gridcolor="#e5e7eb")
    st.plotly_chart(figure, width="stretch")
    st.caption(f"Mínimo en k = {best_k} ({seconds(best_cost)} s), el menor número de llamadas factible es "
               f"{ks[0]}. Cada llamada extra suma unos {number(cost_model.fixed_ms)} ms fijos; por eso el costo "
               "crece con k. Equivale a la Figura 1 de la tesis.")


def cache_buster():
    calibration = read_json(config.LATENCY_CALIBRATION_PATH) or {}
    return calibration.get("design", {}).get("cache_buster_template", "Muestra {:06d}.\n")


def measurement_tab(key, prepared, results):
    st.markdown("Envía cada segmento a **gemma2:2b** en Ollama con la misma instrucción que en la tesis "
                f"(«{config.LLM_SYSTEM_PROMPT}») y mide la latencia real. Cada llamada lleva un prefijo único para "
                "que la caché de Ollama no la acelere.")
    available, message = ollama_status()
    (st.success if available else st.warning)(message)
    keep_valid("measure_methods", list(results))
    st.session_state.setdefault("measure_methods", [m for m in (DP_CALIBRATED, BASELINE) if m in results])
    methods = st.multiselect("Métodos que se miden", list(results), format_func=METHOD_LABELS.get,
                             key="measure_methods")
    predicted_ms = sum(results[method]["predicted_latency_ms"] for method in methods)
    calls = sum(results[method]["num_calls"] for method in methods)
    st.caption(f"{number(calls)} llamadas · duración estimada {number(predicted_ms / 60000, 1)} min.")
    too_long = predicted_ms > MAX_MEASUREMENT_MINUTES * 60000
    if too_long:
        st.info(f"La medición pasaría de {MAX_MEASUREMENT_MINUTES} minutos. Quita métodos (el DP-t² hace muchas "
                "llamadas) o sube lmax.")
    signature = (key, tuple(methods), tuple(tuple(results[m]["spans"][0]) + (results[m]["num_calls"],)
                                            for m in methods))
    if st.button("Medir latencia real", type="primary", disabled=not available or not methods or too_long):
        template = cache_buster()
        generator = random.Random()
        progress = st.progress(0.0, text="Cargando el modelo…")
        measured = {}
        done = 0
        try:
            run_inference(template.format(generator.randrange(10 ** 6)) + "Hola.", options=default_options())
            for method in methods:
                total = 0.0
                for start, end in results[method]["spans"]:
                    prompt = template.format(generator.randrange(10 ** 6)) + " ".join(prepared.sentences[start:end])
                    total += run_inference(prompt, options=default_options()).latency_ms
                    done += 1
                    progress.progress(done / calls, text=f"{METHOD_LABELS[method]}: llamada {done} de {calls}")
                measured[method] = total
        except Exception as error:
            st.error(f"La medición se detuvo: {error}")
        progress.empty()
        if measured:
            st.session_state["measurement"] = {"signature": signature, "measured": measured}
    stored = st.session_state.get("measurement")
    if stored and stored["signature"] == signature:
        rows = []
        for method, latency in stored["measured"].items():
            predicted = results[method]["predicted_latency_ms"]
            rows.append({
                "Método": METHOD_LABELS[method],
                "Llamadas": results[method]["num_calls"],
                "Latencia medida (s)": seconds(latency),
                "Latencia predicha (s)": seconds(predicted),
                "Diferencia": f"{number((predicted / latency - 1) * 100, 1)} %",
            })
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption("Una sola repetición en el equipo actual; la tesis usa la mediana de cinco repeticiones con el "
                   "equipo libre. Una diferencia negativa indica que el modelo subestima la latencia.")
    elif stored:
        st.caption("Hay una medición anterior con otros parámetros o métodos; vuelve a medir para verla aquí.")


def thesis_tab():
    statistics = read_json(os.path.join(config.OUTPUTS_DIR, "statistical_results.json"))
    validation = read_json(os.path.join(config.OUTPUTS_DIR, "cost_model_validation.json"))
    st.markdown("Resultados sobre los 12 documentos de **B-evaluación**, leídos de `outputs/` del repositorio.")
    if statistics:
        rows = []
        for lmax, versus_baseline in statistics.get("h1_latency_vs_baseline", {}).items():
            versus_quadratic = statistics.get("h1_latency_vs_quadratic", {}).get(lmax, {})
            calls = statistics.get("h1_calls", {}).get(lmax, {})
            rows.append({
                "lmax": number(int(lmax)),
                "Llamadas DP / Baseline": f"{number(mean(calls.get('dp_calls')), 2)} / "
                                          f"{number(mean(calls.get('baseline_calls')), 2)}",
                "Latencia DP / Baseline (razón)": number(versus_baseline.get("geometric_mean_ratio"), 3),
                "Cota superior 95 %": number(versus_baseline.get("ratio_upper_one_sided_95"), 3),
                "No inferior (margen 5 %)": "sí" if versus_baseline.get("non_inferior") else "no",
                "Latencia DP / DP-t² (s)": f"{seconds(versus_quadratic.get('treatment_mean', 0))} / "
                                           f"{seconds(versus_quadratic.get('control_mean', 0))}",
                "p Holm frente a DP-t²": number(versus_quadratic.get("p_value_holm"), 4),
            })
        st.markdown("**H1 · eficiencia, con latencia medida.** El DP calibrado usa el mínimo de llamadas, no es "
                    "más lento que el Baseline y es mucho más rápido que la formulación original.")
        st.dataframe(rows, hide_index=True, width="stretch")
        h2 = statistics.get("h2_primary_mean_pk_over_lmax", {})
        baseline_tests = statistics.get("secondary_pk_vs_baseline", {})
        holm = [test.get("p_value_holm") for test in baseline_tests.values() if test.get("p_value_holm") is not None]
        st.markdown(
            f"**H2 · coherencia.** Pk medio del DP calibrado {number(h2.get('treatment_mean'), 3)} frente a "
            f"{number(h2.get('control_mean'), 3)} sin el término de coherencia ({h2.get('treatment_better', '—')} "
            f"documentos mejores, {h2.get('ties', '—')} igual; Wilcoxon unilateral, p = {number(h2.get('p_value'), 3)}). "
            f"Frente al Baseline no hay diferencia de calidad (p Holm ≥ {number(min(holm) if holm else None, 2)})."
        )
    else:
        st.info("No se encontró `outputs/statistical_results.json`; ejecuta `experiments/reproduce.py`.")
    if validation:
        per_call = validation.get("by_source", {}).get("inference_efficiency_long_eval", {}).get("per_call", {})
        direct = per_call.get("calibrated_direct", {})
        st.markdown(f"**Validación del modelo de costo.** En B-evaluación la latencia predicha explica la medida por "
                    f"llamada con R² = {number(direct.get('r2'), 3)} (error absoluto medio "
                    f"{number(direct.get('mae_ms'))} ms; criterio R² ≥ 0,7).")
    captions = {name: caption for name, caption in FIGURES
                if os.path.exists(os.path.join(config.OUTPUTS_DIR, "figures", "tesis", f"{name}.png"))}
    if captions:
        keep_valid("thesis_figure", list(captions))
        name = st.selectbox("Figura de la tesis", list(captions), format_func=captions.get, key="thesis_figure")
        st.image(os.path.join(config.OUTPUTS_DIR, "figures", "tesis", f"{name}.png"), caption=captions[name],
                 width="stretch")


def main():
    st.set_page_config(page_title="Inferencia segmentada con DP", page_icon="✂️", layout="wide")
    st.title("Inferencia segmentada con programación dinámica")
    st.caption("Tesis de grado · Carrera de Informática · UMSA · 2026 — «Optimización de la inferencia segmentada "
               "en Modelos de Lenguaje Largo (LLM) mediante programación dinámica»")
    with st.expander("Cómo leer esta aplicación"):
        st.markdown(
            "1. **El problema.** Un documento que no cabe en la ventana del modelo se divide en segmentos de hasta "
            "*lmax* tokens, y cada segmento es una llamada al modelo.\n"
            "2. **El costo.** Cada llamada tiene un costo fijo de unos 0,8 s más un costo casi lineal por token "
            "(medido con gemma2:2b). Por eso conviene hacer pocas llamadas.\n"
            "3. **El DP calibrado** busca, de forma exacta, la partición más barata: usa el mínimo de llamadas y, "
            "entre las particiones con ese número, corta donde cambia el tema.\n"
            "4. **La comparación.** La pestaña *Segmentación* compara los métodos de la tesis sobre el documento "
            "elegido; *Costo y llamadas* muestra por qué el mínimo está en el menor número de llamadas; *Medición "
            "real* mide la latencia con Ollama; *Resultados de la tesis* resume H1 y H2."
        )
    source, document, lmin, lmax, weight, tokenizer, methods = sidebar()
    own_text = own_text_input() if source == OWN_TEXT else None
    effective_tokenizer = tokenizer
    if source == OWN_TEXT and tokenizer == "gemma2:2b" and not ollama_status()[0]:
        effective_tokenizer = "gpt-4o"
        st.warning("Para contar los tokens de un texto nuevo con Gemma hace falta Ollama, que no está disponible. "
                   "Se usa o200k_base; los segmentos pueden variar ligeramente.")
    try:
        with st.spinner("Preparando el documento (oraciones, tokens y similitudes)…"):
            prepared, section_cuts, key = load_document(source, document, own_text, effective_tokenizer)
        check_limits(prepared, lmin, lmax)
        results, failures = analyze(key, prepared, tuple(section_cuts), lmin, lmax, weight, methods)
        if DP_CALIBRATED not in results:
            raise InputProblem(friendly_error(failures.get(DP_CALIBRATED, "")))
    except InputProblem as problem:
        st.error(str(problem))
        st.stop()
    except Exception as error:
        st.error(f"No se pudo segmentar el texto: {friendly_error(error)}")
        st.stop()
    run_key = f"{key}:{lmin}:{lmax}:{weight}"
    segmentation, cost, measurement, thesis = st.tabs(
        ["Segmentación", "Costo y llamadas", "Medición real", "Resultados de la tesis"])
    with segmentation:
        segmentation_tab(source, document, lmin, lmax, weight, effective_tokenizer, prepared, section_cuts,
                         results, failures)
    with cost:
        cost_tab(run_key, prepared, lmin, lmax, weight, results)
    with measurement:
        measurement_tab(run_key, prepared, results)
    with thesis:
        thesis_tab()


main()
