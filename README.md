# AI Knowledge Base

**461 practical topics on AI: LLMs, RAG, agents, fine-tuning, computer vision, speech, classical ML and MLOps.**
Each topic has runnable code, trade-offs, gotchas and sources, plus from-scratch NumPy implementations
(attention, backprop, GANs, diffusion, DPO, GRPO and more).

![topics](https://img.shields.io/badge/topics-461-blue)
![format](https://img.shields.io/badge/format-Markdown-lightgrey)
![code checked in CI](https://img.shields.io/badge/code-checked%20in%20CI-brightgreen)

![Browsing the knowledge base in the built-in web app](docs/screenshots/webapp.png)

It is written as plain Markdown so that people and AI coding agents (Codex, Cursor, Copilot and others)
can look things up before they build.

⭐ **If this helps you learn or build, please star the repo.** It helps others find it.

- **Start here:** [INDEX.md](INDEX.md) lists every topic with its tags and use cases.
- **By problem:** [scenarios/](scenarios/) maps an industry or task to the
  recommended approach.
- **Terms:** [glossary.md](glossary.md) defines core terms (KV cache, LoRA, MCP, RAG, ...), each
  linked to the topic that explains it.
- **Advanced AI courses:** [19-course audit and advanced RL/NeuroAI pathway](learning-paths.md#advanced-ai-courses-and-tutorials-2026-11-17).
- **Learning:** [learning-paths.md](learning-paths.md) gives ordered reading paths by role
  (beginner, LLM engineer, agent builder, ML engineer, CV, speech, MLOps).
- **ChatGPT knowledge-base routing:** [CHATGPT-KB-ROUTER.md](CHATGPT-KB-ROUTER.md) maps this AI KB to the software engineering, cybersecurity, medical, game design and optional private personal KBs, with reusable ChatGPT Project instructions.
- **For agents:** [AGENTS.md](AGENTS.md) explains how to consult the base and how to extend it;
  [llms.txt](llms.txt) is a compact one-line-per-topic index ([llmstxt.org](https://llmstxt.org/) format),
  generated with INDEX.md.
- **External repository candidates:** [33 third-party projects for deferred review](references/third-party-repository-review-2026-10.md), with project-specific GitHub issues and evaluation criteria.

## Artificial intelligence and machine learning resources

Use this AI knowledge base as a study and implementation reference for machine learning (ML), deep learning, large language models (LLMs), natural language processing (NLP), retrieval-augmented generation (RAG), AI agents and agentic AI, computer vision, reinforcement learning, model evaluation and MLOps. The topic index and learning paths cover Python implementations, AI engineering and practical model deployment.

For complementary foundations, see the [Computer Science Knowledge Base](https://github.com/faheemkhaskheli9/Computer-Science-Knowledge-Base) (system design and cybersecurity), [Engineering Knowledge Base](https://github.com/faheemkhaskheli9/Engineering-Knowledge-Base) (robotics and engineering simulations), and [Medical Knowledge Base](https://github.com/faheemkhaskheli9/Medical-Knowledge-Base) (medical reference material).

## Search from the command line

```bash
python kb.py search "reduce LLM cost with caching"   # ranked sections; -n 10, --json
python kb.py read prompt-caching-and-cost            # a topic, or one section of it
python kb.py export --trusted > kb.jsonl             # one JSON record per section, for a retrieval system
```

It needs only the Python standard library. `search` exits 1 when nothing matches.

## Layout

One topic per file, grouped by category (`concepts/`, `models/`, `llm-apps/`,
`ml/`, `cv/`, `speech/`, `setup/`, `deployment/`, `scenarios/`). Each file
opens with YAML frontmatter (`tags`, `use_cases`, `status`, `last_verified`,
`sources`) followed by the same sections: Summary, Key concepts, When to use,
Setup & code, Trade-offs, Gotchas, Related, References.

## Which knowledge base answers what

- **This repo (AI KB):** which model, library or AI technique to use and how
  to set it up: LLM APIs, RAG, agents, fine-tuning, CV, speech, local
  inference, model serving and cost.
- **Software Engineering KB**
  (https://github.com/faheemkhaskheli9/Software-Engineering-KnowledgeBase):
  the general system around the model: architecture, APIs, databases,
  caching, queues, load balancing, rate limiting, resilience, SLOs,
  observability, deployment, security and testing.

Deployment and LLM-app topics here end their `## Related` section with
"See also (SE KB)" links to the matching SE KB topic.

## Contributing

Copy [_template.md](_template.md) to start a topic, then run
`python build_index.py` to regenerate the index. It also fails on a broken
`[[link]]` in `glossary.md` or `learning-paths.md`; add a glossary term for a
new core concept. Facts that change over time,
such as model names, prices and context sizes, must cite a source and carry a
`last_verified` date. The generated index includes that date in its **Verified**
column; `stable` is not a guarantee that facts are still current.

```bash
python build_index.py --stale 30          # warn on volatile topics older than 30 days
python build_index.py --strict --stale 90 # also fail on orphan/unreached topics
python -m unittest test_build_index_freshness test_build_index_validation test_llms_txt test_kb test_check_code
```

Staleness warnings cover `models/`, `setup/`, `deployment/`, and topics naming
API model IDs. The default threshold is 90 days; missing or malformed dates
also warn. These warnings do not fail the build, including with `--strict`.

## Web app (view and edit)

A local, stdlib-only app to browse, search and edit these files in the browser, with rendered
Markdown and working `[[wiki-links]]`. Edits write straight to the files here; review and commit with git.

```bash
python3 webapp/server.py --open     # http://localhost:8773 , stdlib only, no install
```

![The AI KB web app showing the topic on RAG basics](docs/screenshots/webapp.png)

Full guide with screenshots: [docs/app-guide.md](docs/app-guide.md)

## Read-only Django site

A read-only Django site over the same Markdown files, with search, category
and tag filters, `[[links]]` and backlinks. It has no database, so edits to the
files show up on refresh. See [docs/app-guide.md](docs/app-guide.md#part-2-the-read-only-django-site).

```bash
pip install -r requirements.txt
python manage.py runserver      # http://127.0.0.1:8000 ; or: runserver 127.0.0.1:8001
python manage.py test webapp
```

Browse the [public knowledge base directory](https://github.com/faheemkhaskheli9/KnowledgeBase) for other disciplines.
