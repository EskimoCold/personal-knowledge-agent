# Personal Knowledge Agent

University information security project. Save notes and links from a browser or Telegram, process them in a worker, and search the results.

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

## Audio notes

Put a multilingual whisper.cpp model such as `ggml-base.bin` in `./models`, set `WHISPER_MODEL_PATH=/models/ggml-base.bin` and rebuild the Compose services. A blank path disables audio intake. The worker uses local FFmpeg and whisper-cli. For native development, install both on the worker's PATH.

Choose **Audio** in the web app, or send an audio file or voice message in an allowed Telegram chat. MP3, Ogg/Opus, WAV, M4A, FLAC and WebM are supported up to 20 MiB and 10 minutes. Decoding and duration checks run in the worker. Original bytes and optional captions stay in PostgreSQL. Keyword search covers the transcript even if summarization later fails. Successful summaries use the normal embedding settings.

## Telegram photos

Set `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ALLOWED_USER_IDS` (comma-separated numeric IDs) and `LOCAL_EMBEDDINGS_URL`. Enable both the `telegram` and `embeddings` Compose profiles. Send a photo with or without a caption in a private chat. Sign in to the web app with the same numeric user ID. The bot saves the largest suitable photo size Telegram supplies and applies the same JPEG/PNG limits as web uploads.
