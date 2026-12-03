"""Number rendering must preserve meaning and nonnumeric content."""

import os

import pytest

from plugins.asr_numeric import NumericOutputNormalizer


@pytest.fixture
def normalizer():
    root = os.environ.get("ASR_NUMERIC_GRAMMAR_DIR")
    if not root:
        pytest.skip("Set ASR_NUMERIC_GRAMMAR_DIR for native grammar integration")
    return NumericOutputNormalizer(root, ("GPT-4.1", "ElevenLabs", "Whisper large-v3", "4Paradigm"))


@pytest.mark.parametrize("language,source,expected", [
    ("en", "One of the Eleven Labs models uses twenty percent.", "One of the Eleven Labs models uses 20%."),
    ("en", "OpenAI measured minus three point five volts.", "OpenAI measured -3.5 volts."),
    ("en", "It started in twenty fifteen.", "It started in 2015."),
    ("en", "Use version three point one zero.", "Use version 3.10."),
    ("en", "zero zero one two three four five six seven", "001234567"),
    ("en", "零一八六一零二二三三四五。", "018610223345"),
    ("en", "18,610,223,345.", "18610223345"),
    ("en", "18,600,223,345.", "18600223345"),
    ("en", "GPT four point one and Whisper large v three", "GPT-4.1 and Whisper large-v3"),
    ("en", "GPT four point two", "GPT 4.2"),
    ("en", "4Paradigm model-v2 user02@example.com https://example.com/v3", "4Paradigm model-v2 user02@example.com https://example.com/v3"),
    ("zh", "公司成立于二零一五年，比例百分之九十三点二。", "公司成立于2015年，比例93.2%。"),
    ("zh", "电压负三点六伏，一起开始。", "电压-3.6伏，一起开始。"),
    ("ja", "二千二十五年、九十三パーセントです。", "2025年、93%です。"),
    ("fr", "Un modèle a vingt cinq millions et trois virgule cinq pour cent.", "Un modèle a 25 millions et 3.5%."),
    ("fr", "quatre vingt dix sept et trois et cinq", "97 et trois et cinq"),
    ("de", "Es sind fünfundzwanzig Prozent.", "Es sind 25%."),
    ("es", "Hay veinticinco por ciento.", "Hay 25%."),
    ("ru", "Это двадцать пять процентов.", "Это 25%."),
    ("th", "มีจำนวนสองล้านคน", "มีจำนวน2000000คน"),
    ("th", "ล้านล้าน", "1000000000000"),
    ("th", "ล้านสองแสน", "1200000"),
    ("zh", "有一万零一名用户。", "有10001名用户。"),
])
def test_native_number_rendering(normalizer, language, source, expected):
    assert normalizer.normalize(source, language) == expected


@pytest.mark.parametrize("language,source", [
    ("en", "I want one of these. Eleven Labs makes speech models."),
    ("zh", "我们一起研究，一直在推进。"),
    ("ja", "今日は新しい音声モデルを紹介します。"),
    ("fr", "Un modèle et une voix."),
    ("th", "จำนวนผู้ใช้เพิ่มขึ้น"),
    ("th", "ความสัมพันธ์และพันธุกรรมมีความสำคัญ"),
    ("th", "มีเชื้อเพลิงหลายล้านแกลลอน"),
    ("th", "ปลาชนิดนี้ศูนย์พันธุ์"),
    ("zh", "每年节省数百万加仑燃料。"),
    ("zh", "一二线城市占百分之四五。"),
    ("zh", "万一失败怎么办"),
    ("zh", "一五一十地说明"),
    ("zh", "十三五规划"),
    ("zh", "九九八十一难"),
    ("zh", "一万一"),
    ("zh", "一千一"),
    ("en", "Use version 3.10."),
    ("zh", "三三两两地出现"),
    ("ja", "万一の事故に備える"),
    ("en", "The year was 2015, not 2014. The ID is 001234567."),
])
def test_preserve_prose_and_actual_values(normalizer, language, source):
    assert normalizer.normalize(source, language) == source


def test_missing_optional_grammar_preserves_text(tmp_path, caplog):
    renderer = NumericOutputNormalizer(tmp_path)
    source = "GPT-4.1 has twenty voices."
    assert renderer.normalize(source, "en") == source
    assert "preserving text" in caplog.text


def test_unsupported_language_is_unchanged(tmp_path):
    assert NumericOutputNormalizer(tmp_path).normalize("uno due", "it") == "uno due"


def _offline_normalizer(tmp_path, model_names=("GPT", "GPT-4.1", "Whisper large-v3", "4Paradigm")):
    """Build a normalizer with minimal lexicon.json and no kaldifst dependency."""
    import json
    lexicon = {
        "digits": {
            "en": ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"],
            "fr": ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf"],
            "de": ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"],
            "th": ["ศูนย์", "หนึ่ง เอ็ด", "สอง ยี่", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า"],
        },
        "words": {"en": ["one", "two"], "fr": ["un", "deux"], "de": ["eins", "zwei"]},
        "extra": {"en": "", "fr": "", "de": ""},
        "connectors": {"en": ["and"], "fr": ["et"], "de": ["und"]},
        "percent": {"en": "percent", "fr": "pour cent", "de": "prozent", "th": "เปอร์เซ็นต์"},
    }
    (tmp_path / "lexicon.json").write_text(json.dumps(lexicon, ensure_ascii=False))
    norm = NumericOutputNormalizer(tmp_path, model_names)
    norm._rewrite = lambda text, lang: text
    return norm


def test_nested_model_and_alphanumeric_protection_does_not_leak_placeholder(tmp_path):
    norm = _offline_normalizer(tmp_path)
    out = norm.normalize("Cross-Attention. GPT-G5, Encoder, Decoder, GPT-4.1.", "fr")
    assert "zzasrprotected" not in out
    assert "GPT-G5" in out
    assert "GPT-4.1" in out


def test_longest_protected_match_and_single_pass_restore_prevent_corruption(tmp_path):
    norm = _offline_normalizer(tmp_path, ("GPT", "Whisper large-v3", "4Paradigm", "4Paradigm Group"))
    assert norm.normalize("Modell GPT-1.234 von 4Paradigm Group.", "de") == "Modell GPT-1.234 von 4Paradigm Group."
    # Intersecting spans (model name overlapping version identifier) must merge cleanly.
    assert norm.normalize("Whisper large-v3.1.234", "de") == "Whisper large-v3.1.234"
    # Adjacent protected tokens must not collapse across placeholder boundaries.
    assert norm.normalize("a@b.com+c@d.com", "en") == "a@b.com+c@d.com"
    # Literal placeholder text inside a URL must never be expanded or resubstituted.
    url_text = "See GPT and https://example.com/zzasrprotectedzazz/path"
    assert norm.normalize(url_text, "en") == url_text


def test_multi_comma_numeric_id_strips_commas_and_preserves_short_lists(tmp_path):
    norm = _offline_normalizer(tmp_path)
    out = norm.normalize("order number 41,852,903,7614.", "en")
    assert "418529037614" in out
    assert "41.852" not in out
    assert norm.normalize("18,610,223,345.", "en") == "18610223345"
    assert norm.normalize("Steps 1,2,3.", "en") == "Steps 1,2,3."
    assert norm.normalize("Years 1999,2000,2001", "en") == "Years 1999,2000,2001"
    assert norm.normalize("Years to avoid: 1999,2000,2001", "en") == "Years to avoid: 1999,2000,2001"


def test_thai_preserves_approximate_range_handles_percent_and_keeps_codes(tmp_path):
    norm = _offline_normalizer(tmp_path)
    assert norm.normalize("ปลูกได้สองสามต้น", "th") == "ปลูกได้สองสามต้น"
    assert norm.normalize("รหัสสองสาม", "th") == "รหัส23"
    assert norm.normalize("รหัส: สองสาม", "th") == "รหัส: 23"
    assert norm.normalize("รหัส #สองสาม", "th") == "รหัส #23"
    assert norm.normalize("รหัสห้าเก้าหนึ่ง", "th") == "รหัส591"
    # Ambiguous ร้อยละสองสาม must not abort normalization or corrupt preceding numbers.
    assert norm.normalize("ร้อยละสองสาม รหัสห้าเก้าหนึ่ง", "th") == "ร้อยละสองสาม รหัส591"
    assert norm.normalize("ข้อสาม ร้อยละสองสาม", "th") == "ข้อสาม ร้อยละสองสาม"
