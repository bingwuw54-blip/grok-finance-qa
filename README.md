# grok-finance-qa

Citation-grounded question answering over long financial documents, built on Grok 4.7.

I work on agentic RAG for financial research (filings, research PDFs, weekly macro
reports). This repo is a small, dependency-light reference implementation of the
retrieval-and-citation loop I use as a baseline before adding a vector store:

1. chunk local documents (`.md` / `.txt`) with overlap,
2. retrieve the top-k chunks with a pure-Python TF-IDF scorer,
3. ask Grok to answer **only** from the retrieved chunks, citing them as `[1]`, `[2]`,
4. print the answer with the retrieved source spans.

No vector database, no framework — just `requests` and an OpenAI-compatible chat
completions endpoint.

## Why Grok

Long financial documents are where retrieval quality and instruction following both
matter: the model has to refuse to invent numbers, keep the units, and point at the exact
passage. This baseline makes it easy to measure how much a model change moves answer
quality on the same retrieval set.

## Backends

The script picks a backend from the environment, so the same code runs against either
provider of Grok 4.7:

| Env var | Endpoint | Default model |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | `https://openrouter.ai/api/v1` | `x-ai/grok-4.7` |
| `XAI_API_KEY` | `https://api.x.ai/v1` | `grok-4.7` |

`OPENROUTER_API_KEY` is checked first. Override the model with `--model`.

## Quickstart

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=your_key_here   # or XAI_API_KEY; see .env.example
python app.py --docs sample_docs --question "What drove revenue growth in FY2025?"
```

Real output from `x-ai/grok-4.7` (via OpenRouter) on the synthetic sample report:

```
Backend: openrouter | Model: x-ai/grok-4.7

Answer:
Revenue growth in FY2025 was driven mainly by the services segment, where revenue rose
31% to USD 0.46bn on the back of new multi-year maintenance contracts signed in the
second half [1]. Product revenue also grew 13% to USD 0.96bn, with volume up 9% and
average selling price up 4% [1]. Total revenue was USD 1.42bn, up 18% year on year [1].

Sources:
[1] sample_report.md (chunk 0): "# Sample Annual Report (SYNTHETIC — fictional company, for demo only) ..."
[2] sample_report.md (chunk 1): "ters, partially offset by pricing actions taken in Q4. Operating margin was 14.2% ..."
[3] sample_report.md (chunk 2): "ly as the new assembly line ramps and input costs normalise. ..."
```

Every number in the answer is traceable to chunk 0, and the model did not pull figures
from the chunks it did not need — which is the behaviour this baseline is meant to test.

A second run on a different question, where the answer sits in a different chunk:

```
$ python app.py --docs sample_docs --question "What happened to gross margin and why?" --max-tokens 400
Backend: openrouter | Model: x-ai/grok-4.7

Answer:
Gross margin declined 120 basis points to 41.8%, mainly on higher input costs for
specialty alloys in the first three quarters, partially offset by pricing actions
taken in Q4 [2].

Sources:
[1] sample_report.md (chunk 1): "ters, partially offset by pricing actions taken in Q4. Operating margin was 14.2% ..."
[2] sample_report.md (chunk 0): "# Sample Annual Report (SYNTHETIC — fictional company, for demo only) ..."
[3] sample_report.md (chunk 2): "ly as the new assembly line ramps and input costs normalise. ..."
```

## Options

| Flag | Default | Meaning |
| --- | --- | --- |
| `--docs` | `sample_docs` | directory with `.md` / `.txt` documents |
| `--question` | required | the question to answer |
| `--top-k` | `4` | number of chunks passed to the model |
| `--model` | backend default | model id, e.g. `x-ai/grok-4.3` for a cheaper run |
| `--max-tokens` | `600` | cap on answer length |
| `--chunk-size` | `800` | characters per chunk |
| `--overlap` | `120` | characters shared between adjacent chunks |
| `--dry-run` | off | retrieve and print chunks without calling the API |

`--dry-run` is useful for checking retrieval quality without spending tokens:

```bash
python app.py --docs sample_docs --question "What happened to gross margin?" --dry-run
```

## Notes / known limits

- Retrieval is lexical (TF-IDF), so paraphrased questions can miss the right chunk;
  the next step is hybrid retrieval with embeddings.
- Chunks are character-based, not token-based, so `--chunk-size` is approximate.
- With a small credit balance, set `--max-tokens`: providers reserve the full default
  output budget up front and reject the request if the balance cannot cover it.
- The sample document is synthetic and contains no real company data.

## License

MIT
