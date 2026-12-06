# Changelog

## [Unreleased]

### Added

- PDF RAG sidebar sliders for chunk size (200 to 2000 characters) and chunk
  overlap (0 to 200 characters, always below the chunk size).

- PDF text extraction using pypdf, including PDFs with compressed content streams.

### Fixed

- PDF RAG chunking now rejects invalid chunk size and overlap values instead
of hanging or skipping text.

## [0.1.0] - 2026-11-30

### Added

- Local Chat with conversation history.
- PDF RAG with local text extraction and keyword retrieval.
- Travel Planner for day-by-day itineraries.
- Code Reviewer with structured findings.
- Text Summarizer for paragraphs and bullet summaries.
- Shared Ollama client for local model discovery and requests.
- App registry and automated checks for folder layout, pinned dependencies, and
  offline app smoke tests on Python 3.10, 3.11, and 3.12.

[Unreleased]: https://github.com/Xylos-Labs/xylos-llm-apps/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Xylos-Labs/xylos-llm-apps/releases/tag/v0.1.0
