# grok-finance-qa

Citation-grounded question answering over long financial documents, built on the Grok API.

I work on agentic RAG for financial research (filings, research PDFs, weekly macro
reports). This repo is a small, dependency-light reference implementation of the
retrieval-and-citation loop I use as a baseline before adding a vector store:

1. chunk local documents (`.md` / `.txt`) with overlap,
2. retrieve the top-k chunks with a pure-Python TF-IDF scorer,
3. ask a Grok model to answer **only** from the retrieved chunks, citing them as `[1]`, `[2]`,
4. print the answer with the cited source spans.

No vector database, no framework — just `requests` and the Grok chat completions API.

## Why Grok

Long financial documents are where retrieval quality and instruction following both
matter: the model has to refuse to invent numbers, keep the units, and point at the exact
passage. This baseline makes it easy to measure how much a model change moves answer
quality on the same retrieval set.

## Quickstart

```bash
pip install -r requirements.txt
export XAI_API_KEY=your_key_here      # or copy .env.example to .env and load it
python app.py --docs sample_docs --question "What drove revenue growth in FY2025?"
```

Example output:

```
Answer:
Revenue grew 18% YoY to USD 1.42bn, driven mainly by the services segment [1],
while gross margin fell 120bp on higher input costs [2].

Sources:
[1] sample_docs/sample_report.md (chunk 3): "Services revenue rose 31% ..."
[2] sample_docs/sample_report.md (chunk 7): "Gross margin declined to 41.8% ..."
```

## Options

| Flag | Default | Meaning |
| --- | --- | --- |
| `--docs` | `sample_docs` | directory with `.md` / `.txt` documents |
| `--question` | required | the question to answer |
| `--top-k` | `4` | number of chunks passed to the model |
| `--model` | `grok-4.7` | Grok model id |
| `--chunk-size` | `800` | characters per chunk |
| `--dry-run` | off | retrieve and print chunks without calling the API |

`--dry-run` is useful for checking retrieval quality without spending tokens.

## Notes / known limits

- Retrieval is lexical (TF-IDF), so paraphrased questions can miss the right chunk;
  the next step is hybrid retrieval with embeddings.
- Chunks are character-based, not token-based, so `--chunk-size` is approximate.
- The sample document is synthetic and contains no real company data.

## License

MIT
