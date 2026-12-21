from datetime import date, datetime

from percepcion.processing.clean import anonymize_text, fingerprint, mentions_company
from percepcion.processing.periods import assign_period, build_periods, window_start
from percepcion.processing.sentiment import SentimentAnalyzer
from percepcion.processing.tagging import tag


def test_periods_and_seasons():
    periods = build_periods(date(2026, 12, 31))
    assert [p.month for p in periods] == [7, 8, 9, 10, 11, 12]
    assert periods[0].label == "Mes 1 (julio 2026)" and periods[0].season == 1 and periods[5].season == 2
    assert window_start(date(2026, 12, 31)) == datetime(2026, 7, 1)
    assert assign_period(datetime(2026, 11, 28), periods).index == 5
    assert assign_period(datetime(2026, 5, 1), periods) is None


def test_anonymization_removes_personal_data():
    out = anonymize_text("Escríbanme a ana.perez@mail.com o al 300 123 4567, cédula 1037654321, @ana_p")
    assert "ana.perez" not in out and "4567" not in out and "1037654321" not in out and "@ana_p" not in out


def test_fingerprint_ignores_case_and_punctuation():
    assert fingerprint("¡Gran descuento en TV!") == fingerprint("gran descuento en tv")


def test_mentions_company_without_accents():
    assert mentions_company("Compré en ALKOMPRAR", ["Alkomprar"])
    assert not mentions_company("Compré en otra tienda", ["Alkomprar"])


def test_tagging_business_taxonomy():
    t = tag("La nevera que compré en Black Friday no ha llegado, pésima entrega", "negativo")
    assert "Electrodomésticos" in t["categorias"]
    assert "Black Friday / Black Days" in t["promociones"]
    assert "Entregas y envíos" in t["quejas"]


def test_short_keywords_are_whole_words():
    assert "App y página web" not in tag("Me encanta Apple", "negativo")["quejas"]
    assert "App y página web" in tag("La app se cierra sola", "negativo")["quejas"]


def test_positive_comments_are_not_counted_as_complaints():
    assert tag("Excelente entrega, muy rápida", "positivo")["quejas"] == []


def test_lexicon_fallback():
    a = SentimentAnalyzer("lexicon")
    labels = [r.label for r in a.predict_many(["Excelente servicio, lo recomiendo", "Pésimo, nunca llegó"])]
    assert labels == ["positivo", "negativo"]


def test_hash_author_handles_missing_values():
    from percepcion.processing.clean import hash_author

    assert hash_author(float("nan")) is None and hash_author(None) is None and len(hash_author("Ana")) == 10


def test_normalize_strips_html_tags():
    from percepcion.processing.clean import normalize

    assert normalize("<i>Black Friday</i> en Alkomprar") == "Black Friday en Alkomprar"


def test_promotion_detected_from_video_context():
    assert "Black Friday / Black Days" in tag("Ya compré el mío, buenísimo", "positivo", "Black Friday Alkomprar 2026")["promociones"]


def test_api_keys_are_redacted_from_errors():
    from percepcion.collectors.base import redact

    msg = redact("403 for url: https://www.googleapis.com/youtube/v3/search?q=x&key=AIzaSECRET123&part=id")
    assert "AIzaSECRET123" not in msg and "key=***" in msg


def test_noise_filter():
    from percepcion.processing.clean import is_noise

    assert is_noise("@usuario ❤❤❤")
    assert is_noise("wosoq😂🎉dlwppow zkessjwwozkddjdjdjdsjzjsnzjqq ddkdloi")
    assert not is_noise("No lo recomiendo mal servicio")
    assert not is_noise("Que cuesta una nevera apartamentera")
    assert not is_noise("Papasote")  # una palabra con sentido se conserva
