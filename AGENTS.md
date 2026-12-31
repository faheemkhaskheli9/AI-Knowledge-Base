# Instructions for AI agents (Claude Code, Codex, Cursor, Copilot, ...)

This repo is a reference knowledge base on AI technologies: models, concepts,
setup/code, deployment, and the real-world scenarios each one fits.

## Consulting it

Fastest, if you can run commands (offline, stdlib only, no install):

```sh
python kb.py search "answers ignore the documents I retrieved"   # ranked sections; -n 10, --json
python kb.py read rag-basics                                     # whole topic; add a section name to read one
```

Search matches words, not meaning: use the terms a textbook would, and try two or three wordings.
A `WEAK` result matches only part of the question, so read it before relying on it. When nothing
comes close, `search` exits 1: say that the base does not cover it instead of guessing.

Otherwise:

1. Read `INDEX.md`. Match your task against the **Tags** and **Use when** columns.
   `llms.txt` is a shorter one-line-per-topic list of the same rows.
2. Read the **full** matched file(s), not just the index row. Follow `[[links]]`
   in the `## Related` section when they apply.
3. For "which approach/model for X?" start in `scenarios/`, which maps
   problems to topic files. `glossary.md` maps a term to the topic that explains
   it; `learning-paths.md` lists ordered reading paths by role (beginner, LLM,
   agents, ML, CV, speech, MLOps).
4. Volatile facts (model names, versions, prices, context sizes) are only as
   fresh as the file's `last_verified` date. If it is older than ~3 months
   and the decision depends on it, check the linked official source first.
5. Mention which file(s) informed your work.

Without a shell, or for a broad question, start at `INDEX.md`; plain text search is
`grep -ril "<keyword>" --include=*.md .`

To load the base into a retrieval system: `python kb.py export > kb.jsonl` (one record per `##`
section: id, path, anchor, tags, sources, hashes, `fresh_until`, `stale`, `expires`, `expired`).
`code_check` says whether the topic's code ran and `evidence_review` whether a second reader checked
its claims; one does not imply the other. `--trusted` keeps `stable` topics that are neither stale nor
expired. `license` is null because this repo has no license file: that is not a permission to reuse.

## Adding or editing a topic

1. Copy `_template.md` into the right category folder. Use one topic per file
   and a kebab-case filename.
2. Fill in every section. Code must be minimal and runnable, and use the
   official SDK/API.
3. Search the web before every knowledge-base update. Prefer original papers, official documentation and standards; verify against the existing topic and backlog first, distinguish preprints from established evidence, and cite the sources actually consulted. Set `last_verified` to today only for evidence reviewed; do not silently refresh unverified facts. Record limitations and an adversarial check. Add runnable standalone examples or link an existing relevant simulation when appropriate.
   Do not invent version numbers, benchmarks or prices; leave them out instead.
4. Link a new topic from at least one existing topic's `## Related` (usually
   its overview topic), or agents following links never reach it. A new
   overview (not from-scratch) topic also needs a link from a `scenarios/` file,
   usually a row in `scenarios/scenario-chooser.md`.
5. Run `python build_index.py` (stdlib only). It regenerates `INDEX.md` and `llms.txt`, fails
   on invalid frontmatter (a missing, duplicate or unknown key, a `category` that is not the folder, a
   `last_verified` that is malformed or in the future), on two topics that share a file name or `id`,
   and on a broken `[[link]]` or `[[link#heading]]` (in topics, `glossary.md` and `learning-paths.md`,
   which are not topics themselves), and warns on orphan topics
   and on overview topics no scenario links to. CI runs it with `--strict`,
   which turns those two warnings into failures (stale warnings stay warnings).
6. Run `python check_code.py <your file>`. It runs the file's python blocks (needs
   numpy etc. installed). Mark a deliberate fragment with `<!-- skip-check: reason -->`
   above its fence; give a slow benchmark `<!-- check-timeout: 900 -->`.
7. Use LF line endings and UTF-8.
8. Add a question a user might ask to `search_eval.json` and run `python -m unittest test_kb`.
9. Renaming a topic: add `id: <old-file-name>` to its frontmatter, so exported ids and
   `kb.py read <old-name>` keep working. Update the `[[links]]` that name it.

### Status
- `draft`: new, or its code has not been run by `check_code.py`.
- `stable`: `check_code.py` ran its code clean and it cites sources (`python check_code.py --promote`
  sets this). It means the code runs, not that the facts are current: check `last_verified`.
  A topic with no python block (`check_code.py` reports "no code") becomes `stable` when every
  URL in `sources` resolves and someone other than its author has read the whole file and found
  no wrong claims; change only its `status:` line and say who reviewed it in the commit.
- `needs-review`: was `stable` and its code now fails, or its facts need re-checking.
Topics whose code needs torch, API keys or downloads stay `draft` until run in a full environment.

`python build_index.py` also warns about topics not verified in 90 days when they sit in
`models/`, `setup/` or `deployment/`, or anywhere else name an API model ID (`claude-...`,
`gpt-...`, `gemini-...`). Example code copies its model ID from the table in
`models/<provider>.md`, so when an ID is retired that table says what replaces it.

A fact with a known end date (an introductory price, a deprecation date) gets
`<!-- valid-until: YYYY-MM-DD -->` on its line; `build_index.py` warns once that date is
14 days away or has passed, whatever the file's `last_verified` says.
Whenever a provider publishes a retirement or shutdown date for a model ID this base names,
add the marker, with the date from the provider's deprecation page, on every line that names
that ID (tables, prose and code comments), and say what replaces it. A "not sooner than" date
is not a retirement date; leave it unmarked. Once the date passes, rewrite the line as history
or drop the ID instead of leaving the marker to warn forever.

Planned improvements live in `ROADMAP.md`.

## Bugs

When you find a bug (in code, tooling, CI or a wrong fact) that you do not fix in the same change,
open a GitHub issue for it right away, labelled `bug`. First search open issues for a duplicate. Give the
symptom, steps to reproduce, the cause with `file:line` when known, and a suggested fix.

## Categories

| Folder | Holds |
|---|---|
| `concepts/` | How AI works: transformers, embeddings, training, fine-tuning, quantization, diffusion, ... |
| `models/` | Model families and providers: what they are good at, how to call them |
| `llm-apps/` | Building with LLMs: prompting, RAG, tool use, agents, MCP, evals, guardrails |
| `ml/` | Classical ML and deep learning workflows (tabular, time series, recommenders) |
| `cv/` | Computer vision tasks and models |
| `speech/` | Speech-to-text, text-to-speech, audio |
| `setup/` | Local environments: GPU/CUDA, Ollama, llama.cpp, Hugging Face, API SDKs |
| `deployment/` | Serving, scaling, cost/latency, MLOps, monitoring |
| `scenarios/` | Industry/problem -> recommended approach, linking the files above |

## Cross-repository ChatGPT routing

For ChatGPT (as well as other assistants), the [shared KB router](CHATGPT-KB-ROUTER.md) lists the AI, software engineering, cybersecurity, medical, game design, chemistry and private personal repositories, retrieval entry points and access limits. Only load the relevant full topics in the current session; this file does not create automatic synchronization.

## Sibling knowledge bases
| Repo | Holds | `webapp/` |
|---|---|---|
| `faheemkhaskheli9/AI-Knowledge-Base` (this one) | AI models, concepts, setup, deployment, scenarios | yes |
| `faheemkhaskheli9/Software-Engineering-KnowledgeBase` | system design: load balancing, caching, queues, rate limits, resilience, SLOs, observability, security, testing; has its own `kb.py` | yes |
| `faheemkhaskheli9/Personal-Knowledge-Base` (private) | the owner's profile, CVs and per-project notes | yes |
| `faheemkhaskheli9/Cyber-Security-Knowledge-Base` | security topics | yes |
| `faheemkhaskheli9/Medical-Knowledge-Base` | clinical reference, medication safety and healthcare AI | no |
| `faheemkhaskheli9/Game-Design-KnowledgeBase` | game design: loops, balance, progression, game feel, levels, narrative, playtesting; has `search.py` | no |
| `faheemkhaskheli9/Chemistry-Knowledge-Base` | chemistry, molecular data, measurement, computational modeling and research safety; has `kb.py` | no |

If a task could use another one and it is not in the session, attach it with `add_repo` (read access
is enough unless you need to push) and clone it next to this one. Where there is a `webapp/`, it is
for manual viewing and editing (`python3 webapp/server.py --open`).
An AI system's general system-design side belongs to the SE KB. Link its topics as plain
"See also (SE KB): <GitHub URL>" lines, never `[[links]]` (the build checks those against this
repo only).

## Chemistry and scientific data

For chemical ML or autonomous scientific discovery, use the Chemistry KB for molecular identity, units, measurement conditions, and domain limitations. Distinguish predictions from measured properties, prevent scaffold/time/source leakage in evaluation, preserve provenance, and require qualified human review before any real-world experiment.
