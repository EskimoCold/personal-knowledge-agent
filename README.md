# Personal Knowledge Agent

University information security project. Save notes, articles and YouTube links from a browser or Telegram, process them in a worker, and search the results.

Save a standalone YouTube watch, Shorts or youtu.be link. The worker looks up the title through YouTube oEmbed using just the video ID. The original link stays in the note, including any timestamp. Keyword search indexes the title and link, and semantic search uses the title when configured. The worker skips video downloads, transcripts and generated summaries. If metadata is unavailable, the note retains the link and shows the error.

## Documents and exports

Open **Import a document** in the notebook to save a UTF-8 Markdown file, a PDF with selectable text, or a Word (.docx) file. Each file becomes one editable note with its filename and extracted text. The limits are 8 MiB per file and 100,000 extracted characters. Word imports include paragraphs and tables from the document body. The notebook keeps the extracted text. Scanned PDFs require an OCR step before upload.

Use **Export all notes** below the results to download your full collection as JSON or Markdown. Both downloads include note contents, tags, and saved photos across all processing states.

## Article privacy

The worker first fetches articles directly. By default, if the page has no readable text or is not HTML, it sends the final URL (including query and fragment) to Keenable for extraction. Set `KEENABLE_ENABLED=false` in `.env` and recreate the worker to disable this fallback. Unreadable pages then fail locally. Normal article fetching still contacts the destination.

## Local photo and semantic search

Copy `.env.example` to `.env`, configure `PKA_WEB_USERS`, and put the Qwen GGUF file named by `MODEL_PATH` in `./models`. Set `LOCAL_EMBEDDINGS_URL=http://embeddings:8000/v1/embeddings` and leave the other `EMBEDDINGS_*` settings empty.

```sh
docker compose --profile embeddings up --build -d --wait embeddings
docker compose --profile embeddings up --build -d
```

The first command downloads the pinned EmbeddingGemma 2 weights into a persistent volume and waits for the model to load. Open the web app at `http://127.0.0.1:8000` to save a note or upload a JPEG or PNG up to 8 MiB and 16 megapixels. After the worker marks the note ready, choose **Meaning** search to find it by meaning or visual details. Notes indexed with a different embedding model remain available through keyword search.

Meaning search retrieves a shortlist from Postgres. The worker's local Qwen model reranks up to 12 matches using their saved text and can answer a question with links to supporting notes. Photos without captions keep their vector ranking. When the model is busy or unavailable, search shows the original vector matches. The worker shares one loaded model with note summarization. Its HTTP endpoint is for trusted Compose services on the project network, and Compose leaves the worker port unpublished.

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
