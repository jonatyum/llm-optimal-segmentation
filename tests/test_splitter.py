from src.segmentation.splitter import split_sentences

CITATION_MARK = "\u200b"


def test_zero_width_citation_marks_do_not_hide_sentence_boundaries():
    first = f"Los elementos innatos de respuesta existen en todas las plantas.{CITATION_MARK * 2}"
    second = "Sin embargo, los vertebrados poseen un tercer nivel de defensa."
    assert split_sentences(f"{first} {second}") == [first, second]


def test_zero_width_characters_inside_a_sentence_are_kept():
    text = f"La inmunidad{CITATION_MARK} protege al organismo de las infecciones."
    assert split_sentences(text) == [text]


def test_abbreviation_with_comma_is_not_split():
    text = "El faro de Alejandría, construido en el siglo III a. C., se convirtió en un icono."
    assert split_sentences(text) == [text]
