# 🧠 Multimodal RAG — Retrieval-Augmented Generation Across Text, Images, Tables & More

> A production-style Multimodal Retrieval-Augmented Generation (RAG) system that ingests heterogeneous documents (PDFs, scanned images, HTML, audio, video, tables), indexes them across multiple modalities, retrieves and reranks the most relevant evidence, and grounds LLM answers in that evidence — with short-term and long-term memory powered by LangGraph.

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python">
  <img alt="LangChain" src="https://img.shields.io/badge/🦜-LangChain-1C3C3C">
  <img alt="LangGraph" src="https://img.shields.io/badge/🕸️-LangGraph-black">
  <img alt="VectorDB" src="https://img.shields.io/badge/VectorDB-Qdrant%20%7C%20Milvus%20%7C%20Weaviate-orange">
  <img alt="Status" src="https://img.shields.io/badge/status-active-brightgreen">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-lightgrey">
</p>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Why Multimodal RAG?](#-why-multimodal-rag)
- [System Architecture](#-system-architecture)
- [Core Concepts (Foundations)](#-core-concepts-foundations)
- [1. Document Loaders](#1--document-loaders)
- [2. Chunking Strategies](#2--chunking-strategies)
- [3. Embedding Models](#3--embedding-models)
- [4. Indexing & Vector Stores](#4--indexing--vector-stores)
- [5. Retrieval Techniques](#5--retrieval-techniques)
- [6. Reranking Techniques](#6--reranking-techniques)
- [7. Generation & Grounding](#7--generation--grounding)
- [8. Evaluation Metrics](#8--evaluation-metrics)
- [9. Memory — Short-Term & Long-Term (LangGraph)](#9--memory--short-term--long-term-langgraph)
- [Tech Stack & Libraries](#-tech-stack--libraries)
- [Installation](#-installation)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Roadmap](#-roadmap)
- [Interview Prep](#-interview-prep)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🔍 Overview

**Multimodal RAG** extends classic text-only RAG to any combination of modalities a real document actually contains — body text, tables, figures, charts, scanned pages, embedded images, and even audio/video transcripts. Instead of forcing everything into a single text pipeline (and silently losing every table, chart, and diagram along the way), this system routes each modality through a loader, chunker, and embedder suited to it, indexes everything into a shared (or modality-aware) vector space, and retrieves + reranks across all of it before generation.

Every stage — loading, chunking, embedding, retrieval, reranking, evaluation, memory — is implemented as a **swappable module** behind a common interface, so the pipeline can be reconfigured (e.g., swap BM25 for hybrid search, swap a cross-encoder reranker for an LLM reranker) without touching the rest of the system.

---

## ❓ Why Multimodal RAG?

Plain text-only RAG silently fails on real-world documents:

- 📊 **Tables become garbage** — flattening a table into raw text loses row/column structure; the LLM can no longer answer "what was Q3 revenue in the EMEA row?"
- 🖼️ **Figures and charts are invisible** — a PDF's most information-dense content (a plot, a diagram, an architecture figure) is completely skipped by a text-only extractor
- 📄 **Scanned documents are unreadable** — a photographed or scanned page has no extractable text layer at all without OCR
- 🎙️ **Audio/video content is locked away** — a recorded lecture or meeting has zero text to retrieve unless it's transcribed first
- 🔗 **Cross-modal questions are impossible** — "What does the chart on page 4 show, and how does that relate to the paragraph above it?" requires reasoning that spans both an image and nearby text simultaneously

**Why not just caption every image with an LLM and treat everything as text?** That's a valid *simplification strategy* (see [Embedding Models](#3--embedding-models) — the "captioning bridge" approach), but it throws away visual detail a caption can't fully capture (exact chart values, layout, fine print in a diagram) and adds a captioning-LLM call to every image at ingestion time. True multimodal embedding (e.g., CLIP) instead lets an image be retrieved *directly* by a text query's semantic similarity, without ever converting it to a lossy text description.

---

## 🏗️ System Architecture

```
                              Raw Documents
        (PDF, DOCX, HTML, images, audio, video, CSV, web pages)
                                    │
                                    ▼
                         ┌────────────────────┐
                         │   Document Loaders   │  (modality-specific)
                         └──────────┬─────────┘
                                    ▼
                         ┌────────────────────┐
                         │      Chunking        │  (text / table / image-aware)
                         └──────────┬─────────┘
                                    ▼
                         ┌────────────────────┐
                         │  Embedding Models     │  (text / image / multimodal)
                         └──────────┬─────────┘
                                    ▼
                         ┌────────────────────┐
                         │  Vector Store Index   │  (Qdrant / Milvus / Weaviate)
                         └──────────┬─────────┘
                                    │
                     ┌──────────────┴───────────────┐
                     │            Query               │
                     ▼                                 │
            ┌────────────────────┐                    │
            │   Retrieval Layer    │◄───────────────────┘
            │ (dense/sparse/hybrid) │
            └──────────┬─────────┘
                        ▼
            ┌────────────────────┐
            │      Reranking        │  (cross-encoder / ColBERT / LLM)
            └──────────┬─────────┘
                        ▼
            ┌────────────────────┐
            │   LLM Generation      │  (grounded on top-k reranked context)
            └──────────┬─────────┘
                        ▼
            ┌────────────────────┐
            │  Evaluation Layer      │  (RAGAS / DeepEval — offline & online)
            └────────────────────┘

                Cutting across every stage above:
            ┌───────────────────────────────────────┐
            │   Memory (LangGraph)                     │
            │   Short-term: conversation state          │
            │   Long-term: persisted user/episodic facts │
            └───────────────────────────────────────┘
```

**Why this exact stage order?** Each stage's output is a hard dependency for the next: you cannot embed a chunk that hasn't been created, cannot retrieve from an index that hasn't been built, and cannot rerank candidates that haven't been retrieved. The one deliberate exception is **memory**, which is drawn cutting across every stage because it isn't a single pipeline step — it's contextual state that both *feeds into* retrieval (e.g., "what did the user already ask about?") and gets *written to* after generation (e.g., "remember this fact for next time").

---

## 🧬 Core Concepts (Foundations)

### What makes RAG "multimodal"? — a shared embedding space

```
Text-only RAG:                          Multimodal RAG:

  "Q3 revenue"                            "Q3 revenue"        [chart.png]
       │                                        │                  │
       ▼                                        ▼                  ▼
  Text Encoder                          Text Encoder          Image Encoder
       │                                        │                  │
       ▼                                        └────────┬─────────┘
  [0.2, -0.5, ...]                                        ▼
                                              SAME 512/768-dim vector space
                                          [0.2,-0.5,...]   [0.19,-0.48,...]
                                          (close together if the chart
                                           actually shows Q3 revenue)
```

**Why must text and image embeddings land in the *same* vector space to be useful together?** Cosine similarity (or dot product) is only meaningful when comparing vectors that were trained to be comparable. If text embeddings come from one model and image embeddings from an unrelated model, their vector spaces have no learned relationship — a "close" text-image distance would be numerically computable but semantically meaningless. Models like **CLIP** are explicitly trained via contrastive learning so that a text description and its matching image are pulled close together in one *shared* space, while unrelated pairs are pushed apart — this is what makes "search images using a text query" possible at all.

### Contrastive learning — how CLIP learns a shared space

```
Training batch: N (image, caption) pairs

                    Image 1   Image 2   Image 3  ...
       Caption 1  [ 0.9  ] [ 0.1  ] [ 0.05 ]        ← should be HIGH (matching pair)
       Caption 2  [ 0.1  ] [ 0.85 ] [ 0.12 ]        ← diagonal = matches
       Caption 3  [ 0.05 ] [ 0.1  ] [ 0.91 ]

Loss: maximize diagonal similarity, minimize off-diagonal similarity
      (InfoNCE / contrastive loss, computed across the full batch)
```

**Why train on (image, caption) pairs at internet scale instead of hand-labeled categories?** Traditional image classifiers require a fixed label set decided in advance ("cat", "dog", ...), which can never generalize to a query it wasn't trained on. Contrastive pretraining on hundreds of millions of naturally-occurring (image, alt-text) pairs from the web teaches the model *open-vocabulary* alignment — any text string can become a "query," not just a predefined class name — which is exactly the flexibility a RAG retriever needs.

### The "captioning bridge" alternative

```
Image → Vision-Language Model (e.g. GPT-4V, LLaVA) → "A bar chart showing Q3
                                                        revenue rising 12%
                                                        YoY, EMEA highest"
                                        │
                                        ▼
                              Standard text embedder
                                        │
                                        ▼
                              Same text vector space as everything else
```

**Why would you choose captioning over a native multimodal embedder like CLIP?** Captioning lets you reuse a single, well-tuned *text* embedding model and a single text-only vector index for everything — simpler infrastructure, and the caption can capture things CLIP embeddings compress away (precise numbers, relationships between chart elements). The tradeoff is an LLM call per image at ingestion time (cost + latency) and a hard dependency on the captioning model's accuracy — a chart mis-described at ingestion time becomes permanently unretrievable for any question relying on the part it got wrong. Production multimodal RAG systems often use **both**: CLIP embeddings for direct visual similarity search, and captions as an additional retrievable text surface for the same image.

---

## 1. 📥 Document Loaders

The first stage — deciding *how* to pull structured, retrievable content out of an arbitrarily messy source file.

```
                         Raw File
                            │
                            ▼
                     Detect File Type
         ┌───────┬───────┬───────┬───────┬────────┬────────┐
         ▼        ▼        ▼       ▼        ▼        ▼        ▼
       PDF      DOCX     HTML    Image    Audio    Video    CSV/
     Loader    Loader   Loader  Loader   Loader   Loader   Structured
```

### 1.1 PDF Loaders

| Loader | Technique | Best for |
|---|---|---|
| `PyPDFLoader` | Text-layer extraction via `pypdf` | Fast, native-text (non-scanned) PDFs |
| `PDFPlumberLoader` | Layout-aware extraction (positions, tables) | PDFs with tables/columns that need structure preserved |
| `UnstructuredPDFLoader` | Element-level parsing (title, list, table, figure) | Mixed-content PDFs needing element type tags |
| `PyMuPDF (fitz)` | Fast text + embedded image extraction | Extracting images alongside text in one pass |
| `Unstructured (hi_res)` + OCR | Layout model + Tesseract/PaddleOCR | **Scanned** PDFs with no text layer |

**Why does PDF need so many different loaders instead of one?** A PDF is a rendering format, not a data format — it stores instructions for drawing glyphs and images on a page, not a structured document tree. "Extracting text" from a PDF is fundamentally a *reconstruction* problem, and different reconstruction strategies trade off speed vs. structural fidelity vs. handling of non-text content (tables, images, scanned pages) differently — there's no single strategy that's simultaneously fastest, most structure-preserving, and OCR-capable.

```
Native-text PDF:  "Q3 Revenue: $4.2M"  → text layer present → direct extraction (fast)
Scanned PDF:      [photograph of a page] → NO text layer → must OCR (slow, error-prone)
```

**Why is OCR necessary for scanned PDFs specifically?** A scanned page is stored as a raster image (pixels), not as text — there is no character data to extract at all, only a picture of characters. OCR (Optical Character Recognition) runs a trained model that recognizes glyph shapes and outputs the text they represent; without it, a scanned PDF loader would return an empty string.

### 1.2 Table Extraction

```
PDF page with a table
        │
        ▼
  Layout Detector (e.g. LayoutLM / Table Transformer)
        │
        ▼
  Bounding box for the table region
        │
        ▼
  Cell-structure recognition (rows × columns)
        │
        ▼
  Structured output: pandas DataFrame / Markdown table / HTML <table>
```

**Why extract tables as structured objects instead of flattened text?** Flattening `| Region | Q3 |` `| EMEA | $4.2M |` into `"Region Q3 EMEA $4.2M"` destroys the row-column association — an LLM reading the flattened text has no reliable way to know `$4.2M` belongs to `EMEA` rather than some other row. Preserving structure (as Markdown/HTML, which LLMs are well-trained to parse) keeps that association explicit and retrievable.

### 1.3 Image Loaders

| Approach | Output | Used for |
|---|---|---|
| Direct embedding (CLIP/SigLIP) | Dense vector, no text | Visual similarity search |
| Captioning (BLIP-2, GPT-4V, LLaVA) | Natural-language description | Text-searchable image content |
| OCR on image | Extracted text (if any) | Screenshots, scanned figures with embedded text |
| Layout-aware figure extraction | Cropped image + surrounding caption/context text | Preserving figure-caption pairing from source PDF |

### 1.4 Audio / Video Loaders

```
Audio/Video File
        │
        ▼
  Speech-to-Text (Whisper)
        │
        ▼
  Timestamped transcript segments
        │
        ▼
  ["[00:00-00:12] Welcome to the Q3 earnings call...",
   "[00:12-00:45] Revenue grew 12% year over year...", ...]
        │
        ▼
  Treated as text documents downstream (chunking, embedding, retrieval)
        │
        ▼
  Timestamps preserved as metadata → enables "jump to the moment this was said"
```

**Why keep timestamps as metadata instead of discarding them after transcription?** Once transcribed, audio/video content is functionally text and flows through the same chunking/embedding/retrieval pipeline as everything else — but the *one* thing unique to this modality (a specific moment in time) is lost forever if not carried along as metadata. Keeping `start_time`/`end_time` on each chunk lets a downstream UI answer "show me exactly where in the recording this was said," which is often the actual value proposition of indexing audio at all.

### 1.5 Web / HTML Loaders

| Loader | Technique |
|---|---|
| `WebBaseLoader` | `requests` + `BeautifulSoup`, strips boilerplate (nav, footer, ads) |
| `PlaywrightURLLoader` | Headless browser rendering — needed for JS-rendered pages |
| `SitemapLoader` | Crawls an entire site via its `sitemap.xml` |

**Why does a JS-heavy page need a headless browser instead of a simple HTTP GET?** A plain `requests.get()` only returns the server's initial HTML response — for a Single Page Application (React/Vue/etc.), the actual content is injected into the DOM *after* JavaScript executes in a browser. A tool like Playwright actually runs that JavaScript in a real (headless) browser engine before scraping, so the loader sees the same fully-rendered DOM a human visitor would.

### 1.6 Structured Data Loaders

```
CSV / SQL / JSON
        │
        ▼
  Row-level or schema-aware chunking
        │
        ▼
  Each row (or logical group of rows) → one retrievable "document"
        + full column schema kept as metadata for context
```

**Why treat structured data differently from free text at the loader stage?** A CSV row like `("EMEA", "Q3", 4200000)` has no useful meaning to a text embedder without its column headers — the raw values are just numbers and short strings. Structured loaders attach the schema (column names, types) to each chunk so downstream stages can render it back into a self-describing sentence (`"Region: EMEA, Quarter: Q3, Revenue: $4.2M"`) before embedding, rather than embedding bare, context-free tokens.

---

## 2. ✂️ Chunking Strategies

Chunking decides *where to cut* extracted content into retrievable units — arguably the single highest-leverage design decision in a RAG pipeline, since a bad chunk boundary can permanently separate a question from its answer.

```
                     Extracted Document
                            │
        ┌──────────┬────────┼────────┬───────────┬─────────────┐
        ▼          ▼         ▼        ▼           ▼             ▼
  Fixed-Size   Recursive  Semantic  Document-  Sliding-      Agentic /
  Chunking     Character  Chunking  Based       Window        LLM-based
                Chunking            (Markdown/  Chunking      Chunking
                                     HTML-aware)
```

### 2.1 Fixed-Size Chunking

```
Text: "The quick brown fox jumps over the lazy dog near the riverbank..."

chunk_size=20 chars, no overlap:
  ["The quick brown fox", " jumps over the lazy", " dog near the riverb", "ank..."]
```

**Why is this the simplest baseline, and why is it often insufficient?** It's trivial to implement (`text[i:i+n]`) and requires no NLP — but it cuts blindly through sentences, words, even mid-token, with zero regard for meaning. A fact split exactly at a chunk boundary becomes two separate, individually meaningless fragments — neither of which will embed close to a query asking about that fact.

### 2.2 Recursive Character Chunking

```
Try to split on: ["\n\n", "\n", ". ", " ", ""]   (in priority order)

Paragraph too long?
  → try splitting on "\n\n" (paragraph breaks)
      still too long?
        → try "\n" (line breaks)
            still too long?
              → try ". " (sentence boundaries)
                  still too long?
                    → fall back to raw character split
```

**Why recurse through a priority list of separators instead of picking one?** This greedily respects the *largest* natural structural boundary that still produces a chunk under the size limit — preferring to split on paragraph breaks over sentence breaks over raw characters, because a paragraph break is far more likely to be a genuine topic boundary than an arbitrary character offset. It only falls back to a cruder separator when the finer one still leaves a chunk too large.

### 2.3 Semantic Chunking

```
Sentence 1  ──┐
Sentence 2  ──┤ embed each sentence individually
Sentence 3  ──┤
Sentence 4  ──┘
      │
      ▼
Compute cosine similarity between consecutive sentence embeddings

Sim(1,2)=0.91   Sim(2,3)=0.89   Sim(3,4)=0.34 ← big drop = topic shift
      │
      ▼
Cut chunk boundary where similarity drops below threshold

Chunk A: [Sentence 1, Sentence 2, Sentence 3]   (all about the same topic)
Chunk B: [Sentence 4, ...]                       (new topic starts here)
```

**Why is this more expensive but often more accurate than recursive splitting?** It requires embedding every sentence (an embedding-model forward pass per sentence, not free) instead of just counting characters — but it cuts based on *actual semantic discontinuity* rather than a proxy like punctuation. Two consecutive sentences discussing the same fact stay together even if a period happens to fall between them at an inconvenient offset for fixed-size chunking.

### 2.4 Document-Structure-Aware Chunking (Markdown / HTML)

```
# Section 1: Introduction
  paragraph...
## Subsection 1.1
  paragraph...
# Section 2: Results
  paragraph...
        │
        ▼
Split strictly along header boundaries — each section/subsection
becomes its own chunk, with header hierarchy preserved as metadata:
  {"chunk": "...", "h1": "Section 1: Introduction", "h2": "Subsection 1.1"}
```

**Why is header-aware splitting preferable when the source has explicit structure?** Markdown/HTML headers are the *author's own* signal of topic boundaries — using them directly is more reliable than any inferred method (character count, embedding similarity) because it's ground truth, not an approximation. Preserving the header path as metadata also lets retrieval later filter or boost by section (e.g., "only search within 'Results' sections").

### 2.5 Sliding Window (Overlapping) Chunking

```
chunk_size=100, overlap=20

Chunk 1: [chars 0–100]
Chunk 2: [chars 80–180]     ← 20-char overlap with Chunk 1
Chunk 3: [chars 160–260]    ← 20-char overlap with Chunk 2
```

**Why deliberately duplicate content at chunk boundaries?** Without overlap, a fact that happens to straddle exactly one chunk boundary is split and effectively destroyed in both resulting chunks. Overlap ensures that any span of text short enough to fit within the overlap region appears *completely intact* in at least one chunk, at the cost of some redundant storage and a slightly larger index.

### 2.6 Agentic / LLM-Based Chunking

```
Full document → LLM prompt: "Split this into self-contained,
                              semantically coherent chunks. Each
                              chunk should make sense read in isolation."
        │
        ▼
LLM returns proposed chunk boundaries (or fully rewritten,
self-contained chunks with resolved pronouns/references)
```

**Why is this the most expensive but potentially highest-quality option?** It costs an LLM call (latency + $) per document at ingestion time, but an LLM can apply genuine reading comprehension to the splitting decision — e.g., recognizing that a pronoun ("it", "this approach") needs its referent pulled into the same chunk to remain self-contained, something no similarity threshold or header rule can reliably detect. This is typically reserved for high-value or low-volume document sets where ingestion-time cost is easily justified by retrieval-quality gains.

### 2.7 Multimodal-Aware Chunking

```
PDF page with: paragraph + table + figure
        │
        ▼
  Do NOT split the table across chunk boundaries
  Do NOT separate a figure from its caption
        │
        ▼
  Chunk 1: [paragraph text]
  Chunk 2: [entire table, as one atomic unit] + metadata: type="table"
  Chunk 3: [figure image] + [caption text]     + metadata: type="figure"
```

**Why must tables and figures be treated as atomic, un-splittable units?** Splitting a table mid-row (because it happened to cross a fixed character-count boundary) produces two chunks that are each individually meaningless — half a row has no interpretable value. Multimodal-aware chunking special-cases these content types to never split them regardless of size, sometimes overriding the target chunk size entirely for content that must stay whole to remain useful.

### 2.8 Chunk Size vs. Overlap Tradeoffs

```
Smaller chunks:                          Larger chunks:
  + more precise retrieval                 + more context per chunk
    (less irrelevant text per chunk)         (fewer boundary-split facts)
  − less surrounding context               − more irrelevant text mixed in
  − more chunks → larger index              − retrieval precision drops
                                              (a chunk "about many things"
                                               matches many unrelated queries)
```

**Why isn't there one universally correct chunk size?** It's a direct precision/recall tradeoff at the retrieval stage: smaller chunks make each individual chunk's embedding more specific (higher retrieval precision) but risk losing surrounding context an LLM needs to answer correctly; larger chunks preserve context but dilute the chunk's embedding with content unrelated to any single query, hurting retrieval precision. Typical production defaults land in the 200–800 token range, tuned empirically per document type.

---

## 3. 🧭 Embedding Models

### 3.1 Text Embedding Models

| Model | Dim | Notes |
|---|---|---|
| `text-embedding-3-large` (OpenAI) | 3072 (truncatable) | Strong general-purpose, API-based |
| `Cohere embed-v3` | 1024 | Native support for retrieval-optimized "input_type" (query vs. document) |
| `bge-large-en-v1.5` (BAAI) | 1024 | Open-source, strong on MTEB leaderboard |
| `all-MiniLM-L6-v2` (Sentence-Transformers) | 384 | Fast, lightweight, good for local/edge use |
| `nomic-embed-text` | 768 | Open-source, long-context aware |

```
Sentence  →  Transformer Encoder  →  Pooling  →  Dense Vector
"Q3 revenue        (contextualize        (mean/CLS      [0.21, -0.44,
 grew 12%"          every token)          pooling)        0.09, ...]
```

**Why mean-pooling or `[CLS]`-pooling instead of using all token vectors directly?** Downstream retrieval needs one fixed-length vector per chunk to index and compare with cosine similarity — a variable-length sequence of per-token vectors isn't directly comparable across chunks of different lengths. Pooling compresses the full token sequence into a single fixed-size representation; mean-pooling averages all token vectors (works well with encoders not explicitly trained around a `[CLS]` summary token), while `[CLS]`-pooling relies on that token having been trained to aggregate whole-sequence meaning (as in BERT-family classification setups).

**Why does `Cohere embed-v3` distinguish `input_type="query"` vs. `input_type="document"`?** A search query ("Q3 revenue") and a matching document chunk ("Revenue for Q3 grew 12% year-over-year, driven by...") are *asymmetric* — they're different in length, phrasing, and grammatical form even when they're a perfect match. Some embedding models train **separate** query and document encoders (or apply different prompt prefixes) specifically to optimize this asymmetric matching, rather than assuming queries and documents should embed identically just because they're semantically related.

### 3.2 Image / Vision Embedding Models

| Model | Approach | Notes |
|---|---|---|
| CLIP (`ViT-B/32`, `ViT-L/14`) | Contrastive image-text pretraining | Industry standard; shared text-image space |
| SigLIP | Sigmoid loss instead of softmax contrastive loss | More stable training at scale, strong zero-shot performance |
| ImageBind | Extends CLIP-style alignment to 6 modalities (image, text, audio, depth, thermal, IMU) | True cross-modal retrieval beyond just image+text |

```
Image → Vision Transformer (patches → embeddings) → Pooled vector
Text  → Text Transformer                          → Pooled vector
                    │
                    ▼
        Both vectors in the SAME 512/768-dim space
                    │
                    ▼
        cosine_similarity(image_vec, text_vec) is meaningful
```

**Why does CLIP use a Vision Transformer (ViT) rather than a CNN?** A ViT splits an image into fixed-size patches (e.g., 16×16 pixels), treats each patch like a "token," and runs the same self-attention machinery used for text — this lets the *same architectural family* (Transformers) and the same contrastive training recipe apply uniformly to both modalities, which is part of why CLIP-style models generalize so well: image and text encoders are trained jointly, end-to-end, rather than bolted together after separate training.

### 3.3 Multi-Vector / Late-Interaction Embeddings (ColBERT)

```
Single-vector embedding:                Multi-vector (ColBERT) embedding:

"Q3 revenue grew 12%"                   "Q3 revenue grew 12%"
        │                                        │
        ▼                                        ▼
  ONE 768-dim vector                    ONE 768-dim vector PER TOKEN
  (entire sentence                      ["Q3"→v1, "revenue"→v2,
   compressed to 1 point)                "grew"→v3, "12%"→v4]
```

```
Query: "revenue growth"                Document: "Q3 revenue grew 12% YoY"

MaxSim("revenue", each doc token) = max similarity to "revenue" in doc token set
MaxSim("growth",  each doc token) = max similarity to "growth"  in doc token set

Score = MaxSim("revenue") + MaxSim("growth")      ← late interaction, token-by-token
```

**Why keep a vector per token instead of compressing to one vector, at the cost of far more storage?** A single pooled vector forces the *entire* meaning of a passage through one fixed-size bottleneck — subtle or minority details in a long chunk get diluted or lost in the average. ColBERT's late-interaction approach preserves each token's own vector and computes fine-grained token-to-token relevance at query time (`MaxSim`), which captures precise term-level matches a single compressed vector cannot — at the cost of significantly higher storage (N vectors per chunk instead of 1) and slower scoring (token-by-token comparison instead of one dot product).

### 3.4 Embedding Fusion Strategies for Multimodal Chunks

```
Strategy 1 — Shared space (native multimodal embedder):
  text chunk  → CLIP text encoder  ─┐
  image chunk → CLIP image encoder ─┴─→ ONE shared index, single retrieval pass

Strategy 2 — Separate indices, merged at query time:
  text chunks  → text embedder  → Text Index    ─┐
  image chunks → CLIP           → Image Index   ─┴─→ merge/re-rank combined results

Strategy 3 — Captioning bridge (see Core Concepts):
  image → caption (text) → text embedder → single Text Index
```

**Why might a production system use Strategy 2 (separate indices) instead of one unified index?** Different modalities often warrant different retrieval parameters (a different `top_k`, a different similarity threshold, even a different vector store optimized for each data type's access pattern). Separate indices let each modality be tuned, scaled, and evaluated independently, at the cost of needing an explicit merge/rerank step to combine results into one final ranked list before generation.

---

## 4. 🗄️ Indexing & Vector Stores

| Vector Store | Index Type | Notes |
|---|---|---|
| **FAISS** | HNSW / IVF / Flat | In-process, no server — great for prototyping |
| **Qdrant** | HNSW | Production-grade, supports payload filtering + hybrid search natively |
| **Milvus** | HNSW / IVF-PQ | Built for very large scale (billions of vectors) |
| **Weaviate** | HNSW | Built-in hybrid search (BM25 + vector) out of the box |
| **pgvector** | IVFFlat / HNSW (Postgres extension) | Keeps vectors in the same relational DB as the rest of the app |

### HNSW — why approximate nearest-neighbor search instead of exact search?

```
Exact (brute-force) search:              HNSW (Hierarchical Navigable Small World):

Compare query against                    Multi-layer graph — start at a coarse
EVERY vector in the index                top layer, greedily navigate toward
        │                                the query's neighborhood, then descend
        ▼                                into finer layers for precision
O(N) comparisons                                    │
(exact, but slow                                    ▼
 at large N)                             O(log N)-ish comparisons
                                          (approximate — might miss the single
                                           true nearest neighbor occasionally,
                                           but is dramatically faster)
```

**Why accept "approximate" instead of guaranteed-exact nearest neighbors?** At index sizes typical of production RAG (millions of chunks), brute-force exact search becomes too slow for interactive latency budgets. HNSW trades a small, usually negligible amount of recall (it might return the 2nd-closest vector instead of the literal 1st-closest on rare occasions) for orders-of-magnitude faster search — a tradeoff that's essentially free in practice, since retrieval already returns `top_k` candidates that get reranked downstream anyway.

---

## 5. 🔎 Retrieval Techniques

```
                              Query
                                │
         ┌──────────┬──────────┼──────────┬────────────┬─────────────┐
         ▼          ▼           ▼          ▼            ▼             ▼
      Dense      Sparse      Hybrid    Multi-Query   Parent-Doc    Self-Query
    (vector)     (BM25)    (dense+     Expansion     Retrieval    (metadata
                            sparse)                                filtering)
```

### 5.1 Dense (Vector) Retrieval

```
Query → Embedder → Query Vector
                          │
                          ▼
         cosine_similarity(query_vec, chunk_vec) for every chunk
                          │
                          ▼
                  Top-k highest-similarity chunks
```

**Why dense retrieval over keyword search alone?** Dense retrieval matches on *semantic* similarity, not exact word overlap — a query for "automobile" can retrieve a chunk that only says "car," because their embeddings land close together in vector space even without a shared token. Pure keyword matching would miss this entirely.

### 5.2 Sparse Retrieval (BM25)

```
BM25 score(query, doc) = Σ  IDF(term) · [ f(term, doc) · (k1 + 1) ]
                              ────────────────────────────────
                              [ f(term, doc) + k1 · (1 − b + b · |doc|/avgdl) ]

  IDF(term)       = how RARE (and thus informative) a term is across the corpus
  f(term, doc)    = how many times the term appears in this document
  |doc| / avgdl   = document length normalization (long docs don't win by
                    just containing more words)
  k1, b           = tunable hyperparameters (term-frequency saturation, length norm)
```

**Why does exact keyword search still matter in a world with dense embeddings?** Dense embeddings can under-weight rare, highly specific tokens — a product SKU, an error code, a person's exact name — because these tokens are individually uncommon in the training data the embedder learned from, so their embedding may not capture their significance precisely. BM25 excels at *exactly this case*: it directly rewards exact term matches weighted by how rare/informative that term is, which is precisely what dense retrieval can be weakest at.

### 5.3 Hybrid Retrieval (Dense + Sparse Fusion)

```
Query
  │
  ├──► Dense retrieval  → ranked list A: [doc3, doc7, doc1, ...]
  │
  └──► BM25 retrieval   → ranked list B: [doc7, doc2, doc3, ...]
                              │
                              ▼
                  Reciprocal Rank Fusion (RRF)

  RRF_score(doc) = Σ   1 / (k + rank_i(doc))     across each ranked list i
                                                    (k is a constant, often 60)

  doc3: 1/(60+1) [dense] + 1/(60+3) [sparse] = 0.0164 + 0.0159 = 0.0323
  doc7: 1/(60+2) [dense] + 1/(60+1) [sparse] = 0.0161 + 0.0164 = 0.0325
```

**Why fuse by *rank* (RRF) instead of averaging raw similarity scores?** BM25 scores and cosine-similarity scores live on completely different, incomparable numeric scales — averaging them directly would let whichever method happens to produce larger raw numbers dominate the fusion regardless of actual relevance. RRF sidesteps this entirely by only ever looking at a document's *rank position* within each list (which is scale-free and directly comparable across any two ranking methods), making it a robust default for combining heterogeneous retrieval signals.

### 5.4 Multi-Query Expansion

```
Original query: "How does the chunking affect retrieval?"
        │
        ▼  LLM generates paraphrases
  Q1: "What is the impact of chunk size on retrieval quality?"
  Q2: "Why does chunking strategy matter for RAG accuracy?"
  Q3: "How do chunk boundaries influence search results?"
        │
        ▼
  Retrieve separately for each → union/dedupe the results
```

**Why generate multiple paraphrased queries instead of retrieving once?** A single query embedding is one specific point in vector space, and the "true" relevant content might be phrased in a way that sits slightly outside that single point's nearest neighborhood. Multiple paraphrases sample several nearby points in query-space, widening the net and reducing the chance that a single unlucky phrasing misses relevant content purely due to wording mismatch.

### 5.5 HyDE (Hypothetical Document Embeddings)

```
Query: "What caused the Q3 revenue increase?"
        │
        ▼  LLM generates a HYPOTHETICAL answer (not shown to user)
"Q3 revenue increased due to strong EMEA sales performance and
 the launch of the new product line in August."
        │
        ▼  Embed the HYPOTHETICAL ANSWER (not the original query)
        │
        ▼  Retrieve chunks similar to this hypothetical answer
```

**Why embed a fake, LLM-generated answer instead of the real question?** Questions and their answers are often phrased very differently ("What caused X?" vs. "X was caused by Y, driven by Z") — a question's embedding may sit far from the embedding of its actual answer text in vector space. A hypothetical answer, even if factually imperfect or entirely wrong in its specifics, is *stylistically and structurally* much closer to what a real matching passage looks like, which often improves retrieval even though the hypothetical document itself is never shown to the user or trusted for facts.

### 5.6 Parent-Document / Small-to-Big Retrieval

```
Indexing time:
  Large parent chunk (1000 tokens) split into small child chunks (150 tokens)
  Each CHILD chunk is embedded and indexed
  Each child stores a reference back to its PARENT chunk

Query time:
  Retrieve on small, precise CHILD chunk embeddings (high retrieval precision)
        │
        ▼
  Return the CHILD's PARENT chunk to the LLM (full surrounding context)
```

**Why embed small chunks but return large ones?** This directly resolves the [chunk-size tradeoff](#28-chunk-size-vs-overlap-tradeoffs): small chunks make retrieval matching more *precise* (less irrelevant text diluting the embedding), while returning the larger parent chunk gives the LLM enough surrounding *context* to actually answer well — getting both benefits instead of picking one.

### 5.7 Self-Query Retrieval (Metadata Filtering)

```
Query: "What did the Q3 2024 earnings report say about EMEA revenue?"
        │
        ▼  LLM parses the query into a semantic part + structured filter
  semantic_query = "EMEA revenue commentary"
  metadata_filter = {"quarter": "Q3", "year": 2024, "region": "EMEA"}
        │
        ▼
  Vector search WITHIN the filtered subset only
  (e.g. Qdrant/Weaviate payload filter applied before/alongside the ANN search)
```

**Why separate the query into a semantic part and a structured filter instead of relying on embedding similarity for everything?** Embedding similarity is a soft, probabilistic signal — it can't *guarantee* a result actually has `year == 2024`, only that it's semantically related to "2024." When metadata is available and the query implies exact constraints, applying it as a hard filter guarantees correctness on that dimension, while leaving vector similarity to handle the genuinely fuzzy, semantic part of the query.

### 5.8 Graph-Based Retrieval (Graph RAG)

```
Documents → Entity/Relation Extraction → Knowledge Graph

   (Company)──[reported]──(Q3 Earnings)──[showed]──(Revenue Growth)
        │                                                  │
    [operates_in]                                    [driven_by]
        │                                                  │
   (EMEA Region)                                    (Product Launch)

Query: "What drove EMEA growth?"
        │
        ▼
  Graph traversal from "EMEA" node, following relevant edges,
  pulling in connected entities/facts a pure vector search might miss
```

**Why add a knowledge graph on top of vector retrieval?** Vector similarity only surfaces content *textually or semantically similar to the query* — it's poor at surfacing content connected by *multi-hop relationships* that aren't obviously stated together in any single chunk (e.g., "the product launched in the region that drove growth" spans two separate facts in two separate documents). Graph traversal explicitly follows relationship edges regardless of textual similarity, catching connections vector search structurally cannot.

---

## 6. 🏆 Reranking Techniques

Retrieval optimizes for **recall at low cost** (cast a wide net cheaply); reranking optimizes for **precision at higher cost** (carefully re-score a small candidate set). This two-stage design is the same cost-tiered philosophy used throughout the [Guardrails](#) style of system: cheap-and-broad first, expensive-and-precise second, on a shrunken candidate set.

```
Query
  │
  ▼
Retrieval (top-100, fast, approximate)  ──►  Reranker (top-100 → top-5, slow, precise)
  │                                                     │
  ▼                                                     ▼
Bi-encoder similarity                          Cross-encoder / late-interaction /
(query and doc embedded                        LLM scoring — query and doc seen
 SEPARATELY, compared                          TOGETHER, jointly attended over
 after the fact)
```

### 6.1 Why Bi-Encoders (used for retrieval) Are Fast but Imprecise

```
Bi-Encoder:
  Query  → Encoder → Vector Q  ─┐
                                 ├─► cosine_similarity(Q, D)
  Doc    → Encoder → Vector D  ─┘

  Query and Doc NEVER see each other during encoding —
  each is compressed independently, THEN compared.
```

**Why is this fast enough to search millions of documents, but a ceiling on precision?** Document vectors can be precomputed and indexed **once**, ahead of time — at query time, only the query itself needs encoding, and comparison against millions of precomputed vectors is a fast ANN lookup ([HNSW](#4--indexing--vector-stores)). The precision ceiling comes from the fact that the query and document embeddings are computed in total isolation from each other — neither encoding process can adjust based on what the *other* text actually says, so subtle query-specific relevance signals get lost in each side's independent compression.

### 6.2 Cross-Encoder Reranking

```
Cross-Encoder:
  [Query, Doc] → SAME Transformer, encoded TOGETHER → single relevance score

  "[CLS] What drove Q3 growth? [SEP] Revenue grew 12%, driven by EMEA [SEP]"
                          │
                          ▼
                  Full self-attention between
                  EVERY query token and EVERY doc token
                          │
                          ▼
                  [CLS] → Classification head → relevance score: 0.94
```

**Why is this so much more accurate, and why can't it replace retrieval entirely?** Because the query and document are concatenated and processed *together* through the same attention layers, every query token can directly attend to every document token — capturing fine-grained interactions (negation, specific term co-occurrence, exact phrase matches) a bi-encoder's independently-computed vectors simply cannot represent. The cost is that **nothing can be precomputed**: a fresh forward pass is required for every single query-document pair at query time, which is far too slow to run against millions of documents — hence reranking only a small candidate set (e.g., top-100 from retrieval) rather than the whole index.

### 6.3 ColBERT Late-Interaction Reranking

Already introduced in [§3.3](#33-multi-vector--late-interaction-embeddings-colbert) — used here as a reranking stage rather than (or in addition to) initial retrieval, since its `MaxSim` scoring is more expensive than a single dot product but far cheaper than a full cross-encoder forward pass, making it a useful **middle tier** between bi-encoder speed and cross-encoder precision.

### 6.4 LLM-Based Reranking

```
Candidates: [doc1, doc2, doc3, ..., doc20]
        │
        ▼  Prompt an LLM: "Given the query, rank these documents
                            by relevance, most relevant first."
        │
        ▼
LLM returns a reordered list (sometimes with relevance scores/explanations)
```

**Why use a full LLM as a reranker instead of a purpose-built cross-encoder?** An LLM brings genuine reasoning and world knowledge to the relevance judgment — it can recognize relevance that depends on multi-step inference a fine-tuned cross-encoder was never trained to detect (e.g., understanding that a document about "supply chain delays" is relevant to a query about "why did shipping costs rise," despite minimal lexical overlap). The tradeoff is cost and latency: an LLM call (or several, for pairwise/listwise comparison strategies) per rerank is far more expensive than a lightweight cross-encoder's single forward pass, so this is typically reserved for smaller candidate sets or latency-tolerant applications.

### 6.5 Maximal Marginal Relevance (MMR) — Diversity-Aware Reranking

```
MMR(doc) = λ · Sim(doc, query) − (1 − λ) · max( Sim(doc, already_selected) )

  λ closer to 1 → prioritize pure relevance to the query
  λ closer to 0 → prioritize diversity from already-selected results
```

**Why would you deliberately penalize a highly relevant document for being *similar to an already-picked* one?** Without this penalty, the top-k results from a similarity-ranked list can end up being near-duplicates of each other (five chunks all saying almost the same thing), wasting the LLM's limited context window on redundant information instead of covering the query's different facets. MMR explicitly trades a small amount of pure relevance for coverage diversity, which often improves the *usefulness* of the final context set even though each individual document's raw similarity score is no longer the sole criterion.

---

## 7. 🤖 Generation & Grounding

```
Reranked Top-k Context + Conversation Memory + User Query
                            │
                            ▼
                  Prompt Assembly
       (system instructions + retrieved context +
        chat history + current query, in a structured template)
                            │
                            ▼
                       LLM Call
                            │
                            ▼
              Grounded Answer + Citations
```

**Why explicitly instruct the LLM to cite which retrieved chunk supports each claim?** Without an explicit citation instruction, an LLM has no structural incentive to distinguish "stated in the provided context" from "recalled from its own pretraining" — both feel equally fluent to generate. Requiring inline citations (e.g., `[doc_3]`) forces a traceable link between each claim and its source, which is also what makes downstream [groundedness/hallucination evaluation](#8--evaluation-metrics) tractable — there's now something concrete to check the claim against.

---

## 8. 📊 Evaluation Metrics

### 8.1 Retrieval Metrics

**Precision@k** — of the top-k retrieved chunks, what fraction are actually relevant?

```
Precision@k = (# relevant chunks in top-k) / k
```

**Recall@k** — of all relevant chunks that exist, what fraction did we retrieve in the top-k?

```
Recall@k = (# relevant chunks in top-k) / (total # relevant chunks in corpus)
```

**Why track both instead of just one?** They capture opposite failure modes: high precision with low recall means the system is retrieving *only correct* chunks but *missing* many other relevant ones; high recall with low precision means it's *finding* everything relevant but *burying* it in irrelevant noise. A RAG system needs both — missed relevant content can't be used by the LLM at all, while excess irrelevant content dilutes the LLM's effective context and increases hallucination risk.

**Mean Reciprocal Rank (MRR)** — how high up the ranked list does the *first* relevant result appear, averaged across queries?

```
MRR = (1/|Q|) · Σ  1 / rank_i

  rank_i = position of the FIRST relevant result for query i
  (e.g., if the first relevant doc is at position 3, that query contributes 1/3)
```

**Why does MRR only care about the *first* relevant result?** It's designed for use cases where finding *one good answer quickly* matters more than finding *every* relevant document — appropriate when a single well-grounded chunk is often sufficient to answer a question, and a user's satisfaction depends heavily on not having to look past several irrelevant results first.

**Normalized Discounted Cumulative Gain (NDCG@k)** — rewards relevant results more when they appear *higher* in the ranking, and supports graded (not just binary) relevance.

```
DCG@k = Σ_{i=1}^{k}  rel_i / log2(i + 1)

  rel_i = graded relevance of the result at rank i (e.g., 0–3 scale)
  log2(i+1) = discount factor — later positions count for less

NDCG@k = DCG@k / IDCG@k

  IDCG@k = the DCG of the IDEAL (perfectly sorted) ranking
           — normalizes the score to a fixed 0–1 range, so it's
             comparable across queries with different numbers of
             relevant documents
```

**Why divide by `log2(i+1)` specifically?** It's a smoothly decreasing discount — a relevant document at rank 1 counts (almost) fully, while the same document at rank 10 counts for much less, modeling the realistic assumption that users pay progressively less attention to lower-ranked results. The logarithm (rather than a linear or exponential discount) is an empirically-chosen curve shape that penalizes rank position gradually rather than punitively.

### 8.2 Generation / Answer Quality Metrics (RAGAS-style)

**Faithfulness** — what fraction of claims in the generated answer are actually supported by the retrieved context?

```
Faithfulness = (# claims in answer supported by retrieved context) / (total # claims in answer)
```

This is computed by decomposing the answer into individual claims (often via an LLM) and checking each one against the retrieved context — directly analogous to the [claim-level hallucination detection](#planned-scoring-approach-phase-2--not-yet-implemented) approach used for output-side guardrails: score each atomic claim independently rather than the whole answer as one block, so a single fabricated detail isn't diluted by surrounding accurate content.

**Answer Relevancy** — does the generated answer actually address the question asked (regardless of whether it's factually grounded)?

```
Answer Relevancy ≈ mean cosine similarity between:
    embedding(original query)
    and
    embeddings of several LLM-generated "reverse-engineered" questions
    (questions the LLM infers the ANSWER was trying to address)
```

**Why generate reverse-engineered questions from the answer instead of comparing the answer directly to the query?** An answer and a question are asymmetric text types (like the query/document asymmetry discussed in [§3.1](#31-text-embedding-models)) — directly embedding a long answer and a short question rarely produces a clean similarity signal. Generating several plausible questions the answer *would* be a good response to, then comparing those back to the original question, produces a more apples-to-apples similarity comparison.

**Context Precision** — are the retrieved chunks that *are* relevant ranked near the top (not buried among irrelevant ones)?

```
Context Precision@k = Σ_{i=1}^{k} (Precision@i × relevance_i) / (total # relevant chunks in top-k)
```

**Context Recall** — does the retrieved context contain enough information to fully derive the ground-truth answer?

```
Context Recall = (# ground-truth claims attributable to retrieved context) / (total # ground-truth claims)
```

**Why do RAGAS-style metrics separate "context" quality from "answer" quality into four distinct scores instead of one overall score?** A RAG system has two independently-failing stages — retrieval and generation — and a single blended score can't distinguish *which* stage caused a bad outcome. An answer can be irrelevant *despite* perfect context (a generation failure — Answer Relevancy catches this), or unfaithful *despite* an on-topic answer (a grounding failure — Faithfulness catches this), or simply wrong because the *retriever* never found the right chunks in the first place (a retrieval failure — Context Precision/Recall catch this). Splitting the score into four keeps the failure attributable to the actual stage responsible, which is essential for knowing what to actually fix.

### 8.3 Multimodal-Specific Metrics

| Metric | What it measures |
|---|---|
| **Image-Text Retrieval Recall@k** | Of relevant images for a text query (or vice versa), how many appear in the top-k cross-modal results |
| **CLIPScore** | Cosine similarity between a generated caption's text embedding and its source image's embedding — measures caption-image alignment quality |
| **Table QA Exact Match / F1** | For questions answerable directly from an extracted table, whether the generated answer's cell value(s) exactly (or partially) match ground truth |

### 8.4 Evaluation Libraries

| Library | Role |
|---|---|
| **RAGAS** | Purpose-built RAG evaluation — Faithfulness, Answer Relevancy, Context Precision/Recall, all computable with only (question, answer, context, ground_truth) as input, using an LLM-as-judge internally |
| **TruLens** | Instrumentation + evaluation with "feedback functions," strong for tracing *which pipeline stage* caused a low score |
| **DeepEval** | Pytest-style test framework for LLM apps — treats evaluation metrics as assertions in a CI pipeline |
| **LangSmith** | Tracing, dataset management, and evaluation runs integrated directly with LangChain/LangGraph pipelines |

**Why use an LLM-as-judge for most of these metrics instead of purely rule-based scoring?** Faithfulness, relevancy, and context sufficiency are inherently *semantic* judgments — "does this claim logically follow from this context?" has no reliable regex or exact-match rule, the same way [groundedness/hallucination checking](#planned-scoring-approach-phase-2--not-yet-implemented) in output-side guardrails required LLM reasoning rather than a fixed classifier. Metrics like Precision@k/Recall@k/NDCG *can* be purely rule-based because they only need a binary or graded relevance label per document, which can come from human annotation or a simpler classifier — but scoring free-text claims against free-text context is a reasoning task an LLM is much better suited for.

---

## 9. 🧠 Memory — Short-Term & Long-Term (LangGraph)

```
                          Conversation Turn
                                 │
                                 ▼
                  ┌───────────────────────────┐
                  │      LangGraph State         │
                  └─────────────┬─────────────┘
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                                       ▼
      SHORT-TERM MEMORY                        LONG-TERM MEMORY
   (this conversation only)                (persists across ALL sessions)
              │                                       │
              ▼                                       ▼
     Checkpointer (per-thread)             External store (per-user)
     e.g. in-memory / Redis /              e.g. Postgres / vector DB /
     Postgres checkpoint saver              Redis with a user-namespace
```

### 9.1 Short-Term Memory — Conversation State

```python
from langgraph.graph import StateGraph, MessagesState
from langgraph.checkpoint.memory import MemorySaver

graph = StateGraph(MessagesState)
# ... add retrieval/generation nodes ...

checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)

app.invoke({"messages": [user_message]}, config={"configurable": {"thread_id": "session_42"}})
```

```
Turn 1: "What was Q3 revenue?"          → state.messages = [Turn1]
Turn 2: "How does that compare to Q2?"  → state.messages = [Turn1, Turn2]
                                             │
                                             ▼
                                "that" resolved using Turn1's
                                content, still in the SAME thread's state
```

**Why is short-term memory scoped to a `thread_id` rather than being global?** A single deployed application serves many concurrent, independent conversations — without per-thread scoping, one user's conversation history would leak into another's context, both violating privacy and confusing multi-turn coreference resolution ("that" in User B's turn should never resolve against User A's prior message). The `thread_id` is the isolation boundary that keeps each conversation's state independently checkpointed and retrievable.

**Why use a checkpointer instead of just holding conversation state in memory (a Python variable)?** A raw in-memory variable is lost the moment the process restarts, and cannot be shared across multiple server instances behind a load balancer. A checkpointer (backed by Redis, Postgres, SQLite, etc.) persists state after every graph step, so a conversation can be resumed on a *different* server instance, survive a deploy, or be inspected/replayed for debugging — this is what makes LangGraph's memory production-durable rather than merely process-durable.

### 9.2 Long-Term Memory — Cross-Session Persistence

```python
from langgraph.store.postgres import PostgresStore

store = PostgresStore.from_conn_string(POSTGRES_URI)

# Writing a long-term fact, namespaced per user
store.put(
    namespace=("user_123", "preferences"),
    key="preferred_report_format",
    value={"format": "markdown", "verbosity": "concise"},
)

# Reading it back in an ENTIRELY DIFFERENT conversation, weeks later
prefs = store.get(namespace=("user_123", "preferences"), key="preferred_report_format")
```

```
Short-term memory:                        Long-term memory:
  scoped to thread_id                       scoped to user_id / namespace
  cleared/rotated per session                persists indefinitely
  holds: raw message history                 holds: extracted, durable FACTS
  "what did we JUST talk about"              "what do we PERMANENTLY know
                                               about this user/entity"
```

**Why not just keep growing the short-term conversation history forever instead of maintaining a separate long-term store?** Every message appended to short-term state consumes LLM context-window tokens on every subsequent call — an ever-growing raw transcript becomes prohibitively expensive and eventually exceeds the context window entirely. Long-term memory instead stores *extracted, distilled facts* (not the raw conversation) in an external database, keyed by user/entity rather than by conversation thread, and only the specific facts relevant to the *current* query are pulled back in — keeping the token cost bounded regardless of how many total interactions have happened over the user's history.

### 9.3 Memory Types — A More Granular Breakdown

| Memory type | Analogy | What it stores | Backing store |
|---|---|---|---|
| **Working / short-term** | Human working memory | Current conversation's raw message history | `MemorySaver` / Redis checkpoint / Postgres checkpoint |
| **Episodic (long-term)** | "I remember that specific event" | Summaries of *past conversations/sessions* | Vector DB (semantic recall) or Postgres |
| **Semantic (long-term)** | "I know this fact about the world/user" | Durable facts, preferences, entity profiles | Key-value store (Postgres, Redis) namespaced per user |
| **Procedural (long-term)** | "I know how to do this" | Learned behaviors/instructions the system should follow going forward | Prompt/instruction store, versioned |

**Why distinguish episodic from semantic long-term memory instead of storing everything in one bucket?** They're retrieved differently and serve different purposes: episodic memory ("what did we discuss last Tuesday about the refund policy") is naturally retrieved by *semantic similarity* to the current query — hence it's stored in a vector DB and retrieved much like RAG document retrieval itself. Semantic memory ("the user prefers concise answers," "the user's name is Rakesh") is a small set of durable, structured facts best retrieved by *exact key lookup* (namespace + key), not similarity search — storing both in the same undifferentiated bucket would force one retrieval mechanism to serve two very different access patterns.

### 9.4 Memory-Augmented Retrieval Flow

```
User query arrives
        │
        ▼
Load short-term state (this thread's message history)
        │
        ▼
Load relevant long-term memory
  (semantic facts about this user + episodic recall via vector similarity
   to past conversation summaries)
        │
        ▼
Combine: [long-term facts] + [recent conversation turns] + [current query]
        │
        ▼
Use the COMBINED context to formulate the retrieval query
  (e.g., "compare THIS quarter's revenue to what we discussed last week"
   → resolved into a self-contained retrieval query using memory)
        │
        ▼
Standard retrieval → reranking → generation pipeline (Sections 5–7)
        │
        ▼
AFTER generation: extract any new durable facts from this turn
  and WRITE them back to long-term memory for future sessions
```

**Why does memory retrieval happen *before* document retrieval in this flow?** The user's query itself often can't be correctly interpreted in isolation — "compare that to last week" is not a self-contained, retrievable query until memory resolves what "that" and "last week" refer to. Memory acts as a query-rewriting stage that runs upstream of document retrieval, ensuring the actual search sent to the vector store is unambiguous and complete, rather than trying to have the vector store somehow resolve conversational context it was never designed to handle.

### 9.5 Why LangGraph Specifically (vs. a Simple Chain)

```
Simple chain (LangChain LCEL):           LangGraph:
  linear, one path through                 explicit STATE MACHINE — supports
  the pipeline every time                  branching, loops, conditional
                                            routing, and human-in-the-loop
                                            interrupts
        │                                          │
        ▼                                          ▼
  Hard to model: "if retrieval          Natural to model: retry loops,
  confidence is low, retry with          re-retrieval on low-confidence
  a reformulated query"                  answers, memory writes as explicit
                                          graph nodes, checkpointed at
                                          every step for durability
```

**Why does a graph-based orchestration model fit a memory-augmented multimodal RAG system better than a linear chain?** Real RAG systems need conditional behavior a strictly linear chain struggles to express cleanly — e.g., "if the reranked context still doesn't seem to answer the query, loop back and retrieve again with a reformulated query" or "pause and ask the human for clarification before proceeding." LangGraph models the whole pipeline as an explicit state graph with named nodes and edges (including cycles), and — critically for this section — gives every node's state automatic checkpointing, which is what makes both short-term thread persistence and structured long-term memory writes a natural, first-class part of the orchestration layer rather than a bolted-on side system.

---

## 🛠️ Tech Stack & Libraries

| Layer | Libraries |
|---|---|
| Orchestration | `langchain`, `langgraph` |
| PDF/Doc parsing | `pypdf`, `pdfplumber`, `unstructured`, `PyMuPDF` |
| OCR | `pytesseract`, `paddleocr` |
| Audio/Video transcription | `openai-whisper` / `faster-whisper` |
| Text embeddings | `sentence-transformers`, OpenAI/Cohere APIs |
| Image/multimodal embeddings | `open_clip`, `transformers` (SigLIP/CLIP) |
| Vector stores | `qdrant-client`, `pymilvus`, `weaviate-client`, `faiss-cpu`, `pgvector` |
| Sparse retrieval | `rank_bm25`, Elasticsearch/OpenSearch |
| Reranking | `sentence-transformers` (cross-encoders), `ragatouille` (ColBERT) |
| Evaluation | `ragas`, `deepeval`, `trulens-eval` |
| Memory backing stores | `redis`, `psycopg2`/`asyncpg` (Postgres), LangGraph's built-in checkpoint savers |
| Serving | `FastAPI`, `uvicorn` |

---

## ⚙️ Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt

# Download OCR/NLP assets used by loaders
python -m spacy download en_core_web_lg
```

`requirements.txt` (minimum):

```
langchain
langgraph
sentence-transformers
open_clip_torch
qdrant-client
rank_bm25
ragas
deepeval
unstructured
pdfplumber
faster-whisper
redis
psycopg2-binary
fastapi
uvicorn
```

---

## 🚀 Usage

```python
from pipeline import (
    load_documents,
    chunk_documents,
    embed_and_index,
    HybridRetriever,
    CrossEncoderReranker,
)
from memory import build_graph_with_memory

# 1. Ingest
docs = load_documents("data/")                     # PDFs, images, audio, etc.
chunks = chunk_documents(docs, strategy="recursive_multimodal")
embed_and_index(chunks, store="qdrant")

# 2. Build retrieval + reranking pipeline
retriever = HybridRetriever(top_k=50)
reranker = CrossEncoderReranker(top_k=5)

# 3. Build the LangGraph app with short + long-term memory
app = build_graph_with_memory(retriever, reranker, checkpointer="postgres")

# 4. Query, scoped to a conversation thread
response = app.invoke(
    {"messages": [{"role": "user", "content": "Summarize the Q3 revenue chart"}]},
    config={"configurable": {"thread_id": "user_123_session_1"}},
)
```

---

## 🗂️ Project Structure

```
.
├── loaders/
│   ├── pdf_loader.py
│   ├── image_loader.py
│   ├── audio_video_loader.py
│   └── web_loader.py
├── chunking/
│   ├── recursive_chunker.py
│   ├── semantic_chunker.py
│   └── multimodal_chunker.py
├── embeddings/
│   ├── text_embedder.py
│   ├── clip_embedder.py
│   └── colbert_embedder.py
├── retrieval/
│   ├── dense_retriever.py
│   ├── bm25_retriever.py
│   ├── hybrid_retriever.py
│   └── graph_retriever.py
├── reranking/
│   ├── cross_encoder_reranker.py
│   └── llm_reranker.py
├── memory/
│   ├── short_term.py
│   ├── long_term.py
│   └── graph.py                 # LangGraph state machine definition
├── evaluation/
│   ├── ragas_eval.py
│   └── retrieval_metrics.py
├── tests/
├── requirements.txt
└── README.md
```

---

## 🗺️ Roadmap

- [ ] Add ImageBind support for audio/depth-aware retrieval
- [ ] Implement Graph RAG entity/relation extraction pipeline
- [ ] Add LLM-based listwise reranking option
- [ ] Ship a LangGraph node for automatic long-term fact extraction after each turn
- [ ] Add table-QA specific evaluation harness
- [ ] Benchmark hybrid retrieval fusion weights across document types

---

## 🎓 Interview Prep

<details>
<summary><strong>Loaders & Chunking</strong></summary>

**Q: Why can't a single loader handle every file type?**
Different formats store content in fundamentally different ways — a native-text PDF has an extractable text layer, a scanned PDF doesn't and needs OCR, HTML needs DOM parsing (and sometimes JS rendering), audio needs speech-to-text. Each requires a different extraction technique.

**Q: Why is chunk size a tradeoff rather than something to just maximize or minimize?**
Smaller chunks improve retrieval precision (less irrelevant content per chunk) but lose surrounding context; larger chunks preserve context but dilute the embedding's specificity, hurting precision.

**Q: Why must tables never be split across chunk boundaries?**
A table's meaning depends on row-column structure; splitting mid-row produces two chunks that are each individually uninterpretable.
</details>

<details>
<summary><strong>Embeddings</strong></summary>

**Q: Why do text and image embeddings need to be trained into the same vector space to be compared?**
Cosine similarity is only meaningful between vectors trained to be comparable; unrelated embedding spaces have no learned relationship, so "closeness" between them would be numerically computable but semantically meaningless.

**Q: What's the tradeoff between single-vector and ColBERT-style multi-vector embeddings?**
Single vectors are cheap to store and fast to compare but compress a whole passage into one point, losing fine-grained detail. Multi-vector (ColBERT) keeps a vector per token for precise late-interaction scoring, at much higher storage and compute cost.

**Q: Why might a system caption images instead of using CLIP embeddings directly?**
Captioning reuses a single text-embedding pipeline and can capture precise details (numbers, relationships) CLIP embeddings compress away — at the cost of an LLM call per image and dependency on captioning accuracy.
</details>

<details>
<summary><strong>Retrieval & Reranking</strong></summary>

**Q: Why use hybrid (dense + sparse) retrieval instead of just dense?**
Dense retrieval can under-weight rare, highly specific tokens (SKUs, exact names) that BM25's exact-term matching handles well; combining both covers each other's blind spots.

**Q: Why fuse hybrid retrieval results with Reciprocal Rank Fusion instead of averaging raw scores?**
BM25 and cosine-similarity scores live on incomparable numeric scales; RRF only uses rank position, which is scale-free and safely comparable across different ranking methods.

**Q: Why does reranking exist as a separate stage instead of just retrieving more precisely in the first place?**
Retrieval must stay fast enough to search millions of documents (bi-encoders, precomputed vectors), while reranking can afford to be slow and precise (cross-encoders, joint attention) because it only scores a small, already-filtered candidate set.

**Q: Why does parent-document retrieval embed small chunks but return large ones?**
Small chunks give precise retrieval matching; large parent chunks give the LLM enough context to answer well — this gets both benefits instead of trading one off against the other.
</details>

<details>
<summary><strong>Evaluation</strong></summary>

**Q: Why does RAGAS split evaluation into four separate metrics instead of one overall score?**
Retrieval and generation are independently-failing stages; a single score can't attribute a bad outcome to the right stage. Context Precision/Recall isolate retrieval failures, Faithfulness/Answer Relevancy isolate generation failures.

**Q: Why is Faithfulness computed at the claim level rather than for the whole answer?**
A mostly-accurate answer can contain one fabricated detail; scoring the whole answer as one block risks that fabrication being diluted by the surrounding correct content.

**Q: Why does NDCG discount by `log2(rank+1)`?**
It models the realistic assumption that users pay progressively less attention to lower-ranked results, penalizing relevant documents at low ranks more gently than a harsh linear or step discount would.
</details>

<details>
<summary><strong>Memory</strong></summary>

**Q: Why does short-term memory need to be scoped per thread_id?**
Concurrent users' conversations must stay isolated — without per-thread scoping, one user's context could leak into another's, breaking both privacy and correct coreference resolution.

**Q: Why is long-term memory stored as extracted facts rather than raw conversation history?**
Raw history grows unboundedly and would eventually exceed the context window; extracted, durable facts stay compact and only the relevant ones are pulled into context per query.

**Q: Why distinguish episodic from semantic long-term memory?**
They're retrieved differently — episodic recall uses semantic similarity search over past conversation summaries, while semantic facts are looked up by exact key, so combining them in one undifferentiated store would force a mismatched retrieval mechanism onto one of the two.

**Q: Why use LangGraph instead of a simple linear chain for a memory-augmented RAG system?**
LangGraph models the pipeline as an explicit state graph supporting conditional branching, retry loops, and human-in-the-loop interrupts, with automatic per-node checkpointing — which is what makes both short-term thread persistence and long-term memory writes first-class, durable parts of the orchestration layer.
</details>

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome. Feel free to open a pull request or file an issue.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
