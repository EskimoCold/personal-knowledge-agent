# Personal Knowledge Agent

University information security project. Save notes, articles and YouTube links from a browser or Telegram, process them in a worker, and search the results.

Write a note or paste a link in the web app or Telegram. In a message like `Read this https://example.org/article`, the worker fetches the first HTTP(S) link and keeps the full message. Repeating the same link message reuses the saved note. Different comments on the same link stay separate. Links inside imported documents and media captions stay in the text.

For YouTube watch, Shorts or youtu.be links, the worker looks up the title through YouTube oEmbed using just the video ID. The original link stays in the note, including any timestamp. Keyword search indexes the title and link, and semantic search uses the title when configured. The worker skips video downloads, transcripts and generated summaries. If metadata is unavailable, the note retains the link and shows the error.

## Finding notes

**Keyword** search matches words in any order. Titles, filenames and tags carry more weight than summaries and body text. Literal fragments still find partial names and URLs. Use **Previous** and **Next** to browse keyword results or recent notes in pages of 50. **Filter by tag** accepts one exact generated or custom tag, ignores case and works with either search mode and the save date filters.

The Alembic upgrade builds full-text, trigram and tag indexes for existing notes. PostgreSQL needs the `pg_trgm` extension, available in the Compose database image. Allow time and disk space to build the indexes before starting the updated services.

## Documents and exports

Open **Import a document** in the notebook to save a UTF-8 Markdown file, a PDF with selectable text, or a Word (.docx) file. Each file becomes one editable note with its filename and extracted text. The limits are 8 MiB per file and 100,000 extracted characters. Word imports include paragraphs and tables from the document body. The notebook keeps the extracted text. Scanned PDFs require an OCR step before upload.

Use **Export all notes** below the results to download your full collection as JSON or Markdown. Both downloads include note contents, tags, saved photos, and recordings across all processing states.

## Article privacy

The worker first fetches articles directly. By default, if the page has no readable text or is not HTML, it sends the final URL (including query and fragment) to Keenable for extraction. Set `KEENABLE_ENABLED=false` in `.env` and recreate the worker to disable this fallback. Unreadable pages then fail locally. Normal article fetching still contacts the destination.

## Local photo and semantic search

Copy `.env.example` to `.env`, configure `PKA_WEB_USERS`, and put the Qwen GGUF file named by `MODEL_PATH` in `./models`. Set `LOCAL_EMBEDDINGS_URL=http://embeddings:8000/v1/embeddings` and leave the other `EMBEDDINGS_*` settings empty.

To index words in new photos, set `PHOTO_OCR_LANGUAGES=eng+rus` for local Tesseract. For descriptions, set `PHOTO_DESCRIPTION_URL` to a trusted Ollama endpoint reachable from the worker (for example `http://host.docker.internal:11434/api/generate`) and `PHOTO_DESCRIPTION_MODEL` to an installed vision model. The worker sends a re-encoded image without metadata to this endpoint. Leave both settings blank to disable descriptions. OCR and descriptions work independently, and both are off by default.

The original photo and caption remain intact. Search includes up to 4,000 OCR characters and 1,000 description characters in the extracted text. Check the original image before relying on generated text.

```sh
docker compose --profile embeddings up --build -d --wait embeddings
docker compose --profile embeddings up --build -d
```

The first command downloads the pinned EmbeddingGemma 2 weights into a persistent volume and waits for the model to load. Open the web app at `http://127.0.0.1:8000` to save a note or upload a JPEG or PNG up to 8 MiB and 16 megapixels. After the worker marks the note ready, choose **Meaning** search to find it by meaning or visual details. Notes indexed with a different embedding model remain available through keyword search.

For new and edited text notes, documents and articles, the worker embeds the summary and overlapping passages of the source. **The configured embedding endpoint receives the source text**, including when using an external OpenAI-compatible provider. Long documents take more requests and storage. Existing notes keep their previous vectors. If passage indexing fails or exceeds ten minutes, the summary vector remains usable.

Meaning search ranks each note once by its closest vector. The worker's local Qwen model reranks up to 12 matches using the matching passage when available and can answer a question with links to supporting notes. Photos without searchable text keep their vector ranking. When the model is busy or unavailable, search shows the original vector matches. By default, the worker shares one loaded model with note summarization. Its HTTP endpoint is for trusted Compose services on the project network, and Compose leaves the worker port unpublished.

### Article summaries

`MODEL_PATH` writes final summaries and assigns tags. By default it also summarizes each article section. Set `CHUNK_MODEL_PATH=/models/another.gguf` to use a second local model for sections of articles and oversized notes. Short text notes go straight to the final model. Both files need compatible chat templates and use the same context size and GPU settings. Each distinct file stays loaded, so allow memory for both.

### Search models

Leave `SEARCH_RERANKER_MODEL_PATH` and `SEARCH_ANSWER_MODEL_PATH` blank for a single call to `MODEL_PATH`. Setting either path splits search into ranking followed by a cited answer. Each unset role uses `MODEL_PATH`. Use a chat GGUF that can follow JSON instructions. Files can be shared across roles. The worker serializes inference and keeps each distinct file in memory.

Semantic search has 30 seconds for embedding, retrieval, ranking and answering. Failed ranking keeps the vector order. If only answering fails, the validated ranking remains available. Photos without text stay in their original positions.

To compare models, install the `local-model` extra, export `MODEL_PATH` and `SEARCH_RERANKER_MODEL_PATH`, then run `python -m benchmarks.search`. The [sample results](benchmarks/search.md) cover the worker endpoint.

### NVIDIA GPU

On a host with a compatible NVIDIA driver and [NVIDIA Container Toolkit](https://docs.docker.com/engine/containers/gpu/), use the GPU override:

```sh
docker compose -f compose.yaml -f compose.gpu.yaml --profile embeddings up --build -d --wait embeddings
docker compose -f compose.yaml -f compose.gpu.yaml --profile embeddings up --build -d
```

EmbeddingGemma 2 selects CUDA when PyTorch can see a GPU. It uses the CPU when CUDA is unavailable or the model runs out of GPU memory during loading. For hosts without NVIDIA container support, use the standard startup commands above.

```sh
docker compose -f compose.yaml -f compose.gpu.yaml --profile embeddings exec -T embeddings \
  python -c 'from urllib.request import urlopen; print(urlopen("http://127.0.0.1:8000/health").read().decode())'
```

## Audio notes

Put a multilingual whisper.cpp model such as `ggml-base.bin` in `./models`, set `WHISPER_MODEL_PATH=/models/ggml-base.bin` and rebuild the Compose services. A blank path disables audio intake. The worker uses local FFmpeg and whisper-cli. For native development, install both on the worker's PATH.

Choose **Audio** in the web app, or send an audio file or voice message in an allowed Telegram chat. MP3, Ogg/Opus, WAV, M4A, FLAC and WebM are supported up to 20 MiB and 10 minutes. Decoding and duration checks run in the worker. Original bytes and optional captions stay in PostgreSQL. Keyword search covers the transcript even if summarization later fails. Successful summaries use the normal embedding settings.

## Telegram photos

Set `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ALLOWED_USER_IDS` (comma-separated numeric IDs) and `LOCAL_EMBEDDINGS_URL`. Enable both the `telegram` and `embeddings` Compose profiles. Send a photo with or without a caption in a private chat. Sign in to the web app with the same numeric user ID. The bot saves the largest suitable photo size Telegram supplies and applies the same JPEG/PNG limits as web uploads.
