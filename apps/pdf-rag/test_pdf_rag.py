"""Smoke test for pdf-rag. Runs without an Ollama server."""

import importlib.util
import os

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(__file__), "app.py")
def make_text_pdf(text):
    """Create a small valid PDF containing selectable text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("ascii")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
        ),
        (
            b"<< /Length " + str(len(content)).encode() + b" >>\n"
            b"stream\n" + content + b"\nendstream"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]

    for number, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{number} 0 obj\n".encode())
        pdf.extend(obj)
        pdf.extend(b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")

    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())

    pdf.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF"
        ).encode()
    )

    return bytes(pdf)

spec = importlib.util.spec_from_file_location("app_pdf_rag", APP_PATH)
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def test_smoke_check():
    assert app.smoke_check() is True


def test_chunk_text_empty():
    assert app.chunk_text("") == []


def test_chunk_text_overlap():
    chunks = app.chunk_text("word " * 200, chunk_size=50, overlap=10)
    assert len(chunks) > 1
    assert all(len(c) <= 50 for c in chunks)


def test_default_chunk_settings_are_unchanged():
    assert app.CHUNK_SIZE == 500
    assert app.CHUNK_OVERLAP == 50
    text = "alpha beta gamma " * 100
    assert app.chunk_text(text) == app.chunk_text(text, chunk_size=500, overlap=50)


def test_chunk_text_neighbours_share_exact_overlap():
    text = " ".join("w%d" % i for i in range(400))
    chunks = app.chunk_text(text, chunk_size=200, overlap=37)
    assert len(chunks) > 2
    assert all(len(c) <= 200 for c in chunks)
    for left, right in zip(chunks, chunks[1:]):
        assert left[-37:] == right[:37]


def test_chunk_text_without_overlap_skips_no_text():
    text = " ".join("w%d" % i for i in range(400))
    chunks = app.chunk_text(text, chunk_size=200, overlap=0)
    assert "".join(chunks) == text


@pytest.mark.parametrize(
    "chunk_size, overlap",
    [
        (50, 50),
        (50, 60),
        (0, 0),
        (-5, 0),
        (50, -10),
        (50.0, 10),
        (50, 1.5),
        (True, 0),
        (50, None),
    ],
)
def test_chunk_text_rejects_invalid_settings(chunk_size, overlap):
    with pytest.raises(ValueError):
        app.chunk_text("some text " * 50, chunk_size=chunk_size, overlap=overlap)


def test_chunk_text_rejects_zero_size_for_empty_text():
    with pytest.raises(ValueError):
        app.chunk_text("", chunk_size=0, overlap=0)


def test_chunk_text_rejects_full_overlap_for_whitespace_text():
    with pytest.raises(ValueError):
        app.chunk_text(" ", chunk_size=50, overlap=50)


@pytest.mark.parametrize(
    "chunk_size, expected",
    [(200, 199), (201, 200), (500, 200), (2000, 200)],
)
def test_max_overlap_stays_below_chunk_size(chunk_size, expected):
    assert app.max_overlap(chunk_size) == expected


def test_sidebar_sliders_have_required_ranges_and_defaults(monkeypatch):
    from xylos_llm.client import OllamaClient

    monkeypatch.setattr(OllamaClient, "is_available", lambda self: True)
    app_test = AppTest.from_file(APP_PATH).run()
    assert not app_test.exception
    assert len(app_test.number_input) == 0
    size, overlap = app_test.sidebar.slider
    assert (size.min, size.max, size.value) == (200, 2000, 500)
    assert (overlap.min, overlap.max, overlap.step, overlap.value) == (0, 200, 1, 50)


def test_overlap_slider_max_follows_chunk_size(monkeypatch):
    from xylos_llm.client import OllamaClient

    monkeypatch.setattr(OllamaClient, "is_available", lambda self: True)
    app_test = AppTest.from_file(APP_PATH).run()
    app_test.sidebar.slider[0].set_value(200).run()
    assert not app_test.exception
    overlap = app_test.sidebar.slider[1]
    assert overlap.max == 199
    assert overlap.value < 200


def test_slider_values_reach_retrieval_pipeline(monkeypatch):
    from xylos_llm.client import OllamaClient

    prompts = []
    monkeypatch.setattr(OllamaClient, "is_available", lambda self: True)

    def chat(self, model, messages):
        prompts.append(messages[0]["content"])
        return "ok"

    monkeypatch.setattr(OllamaClient, "chat", chat)
    text = " ".join("Section %d covers refunds." % i for i in range(80))
    question = "Which section covers refunds?"
    passages = app.retrieve(app.chunk_text(text, chunk_size=250, overlap=7), question)
    default_passages = app.retrieve(app.chunk_text(text), question)
    assert passages and passages != default_passages

    app_test = AppTest.from_file(APP_PATH).run()
    app_test.sidebar.slider[0].set_value(250)
    app_test.sidebar.slider[1].set_value(7)
    app_test.text_area[0].input(text)
    app_test.text_input[0].input(question)
    app_test.button[0].click().run()

    assert not app_test.exception
    assert prompts == [app.build_prompt(passages, question)]
    # st.markdown trims surrounding whitespace, and some chunks start with a space.
    shown = [item.value for item in app_test.expander[0].markdown]
    assert shown == [p.strip() for p in passages]


def test_retrieve_no_match():
    chunks = ["cats are cute", "dogs are loyal"]
    assert app.retrieve(chunks, "quantum physics") == []


def test_extract_pdf_bytes():
    pdf_bytes = make_text_pdf("hello world")
    assert app.extract_text_from_pdf_bytes(pdf_bytes) == "hello world"


def test_extract_pdf_bytes_with_empty_text():
    pdf_bytes = make_text_pdf("")
    assert app.extract_text_from_pdf_bytes(pdf_bytes) == ""


def test_answer_shows_the_exact_retrieved_passages(monkeypatch):
    from xylos_llm.client import OllamaClient

    prompts = []
    monkeypatch.setattr(OllamaClient, "is_available", lambda self: True)

    def chat(self, model, messages):
        prompts.append(messages[0]["content"])
        return "Refunds take 14 days."

    monkeypatch.setattr(OllamaClient, "chat", chat)
    app_test = AppTest.from_file(APP_PATH).run()
    text = "Refunds take 14 days. Keep your receipt."
    question = "How long do refunds take?"
    app_test.text_area[0].input(text)
    app_test.text_input[0].input(question)
    app_test.button[0].click().run()

    assert not app_test.exception
    passages = app.retrieve(app.chunk_text(text), question)
    assert passages
    assert prompts == [app.build_prompt(passages, question)]
    assert [item.value for item in app_test.expander[0].markdown] == passages
