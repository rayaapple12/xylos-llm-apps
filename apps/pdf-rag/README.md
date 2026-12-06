# PDF RAG

Ask questions over your PDFs using local chunking, keyword retrieval
and Ollama. No paid vector database and no paid API key are needed.

## Run

```bash
ollama pull llama3.2
pip install -r requirements.txt
streamlit run app.py
```

## Notes

Expand **Retrieved passages** under the answer to see the exact chunks
sent to Ollama. Compare the answer with those excerpts when you need to
verify a detail.

PDF text is extracted from uploaded files using pypdf. Text-based PDFs are
supported, but scanned or image-only PDFs may not contain extractable text.
You can also paste text directly instead of uploading a file.

## Chunking

Two sliders in the sidebar control how the document is split before
retrieval. Both are measured in characters.

- **Chunk size** - 200 to 2000 characters (default 500). Smaller chunks
  give more focused passages; larger chunks give the model more context
  per passage.
- **Chunk overlap** - 0 to 200 characters (default 50). Text repeated
  between neighbouring chunks, so facts near a boundary are not cut in
  half. Overlap is always kept below the chunk size.

The top 3 matching chunks are sent to Ollama, so very small chunks also
mean less context in each answer.

## Config

Copy `.env.example` to `.env` and edit it if needed:

- `OLLAMA_BASE_URL` - Ollama server URL (default http://localhost:11434)
- `OLLAMA_MODEL` - default model (default llama3.2)
