# ChatGPT knowledge-base router

The [KnowledgeBase hub](https://github.com/faheemkhaskheli9/KnowledgeBase) is the canonical public directory. Use its [catalog](https://github.com/faheemkhaskheli9/KnowledgeBase/blob/main/catalog.json) and [cross-domain routes](https://github.com/faheemkhaskheli9/KnowledgeBase/blob/main/cross-domain.md) for all disciplines. This file remains a compatibility guide for existing ChatGPT projects. It is a retrieval map, **not** an automatic ChatGPT integration or a replacement for live sources. Always follow the actual repository's current default branch.

The [central KnowledgeBase catalog](https://github.com/faheemkhaskheli9/KnowledgeBase) now provides the full public domain directory, machine-readable `catalog.json`, offline routing and cross-domain standards.

## Which repository to consult

| Task | Knowledge base | Start with |
|---|---|---|
| AI/ML, deep learning, LLMs, RAG, agents, MCP, computer vision, speech, model selection, evaluation, AI deployment | [AI Knowledge Base](https://github.com/faheemkhaskheli9/AI-Knowledge-Base) | [AGENTS.md](AGENTS.md), [INDEX.md](INDEX.md); optionally [llms.txt](llms.txt) or [scenarios/](scenarios/) |
| Software engineering, Python and API design, architecture, system design, scaling, databases, testing, reliability, DevOps | [Software Engineering Knowledge Base](https://github.com/faheemkhaskheli9/Computer-Science-Knowledge-Base/tree/main/software-engineering) | [AGENTS.md](https://github.com/faheemkhaskheli9/Computer-Science-Knowledge-Base/blob/main/software-engineering/AGENTS.md), [INDEX.md](https://github.com/faheemkhaskheli9/Computer-Science-Knowledge-Base/blob/main/software-engineering/INDEX.md), then matching topics |
| Cybersecurity, secure coding, threat modeling, OWASP, secrets, IAM, cloud/container security, SOC, incident response, AI/LLM security | [Cyber Security Knowledge Base](https://github.com/faheemkhaskheli9/Computer-Science-Knowledge-Base/tree/main/cybersecurity) | [README.md](https://github.com/faheemkhaskheli9/Computer-Science-Knowledge-Base/blob/main/cybersecurity/README.md) (topic index), matching `kb/` files; `CLAUDE.md` is Claude-specific |
| Medicine, symptoms, drug safety, clinical evidence, healthcare AI | [Medical Knowledge Base](https://github.com/faheemkhaskheli9/Medical-Knowledge-Base) | [AGENTS.md](https://github.com/faheemkhaskheli9/Medical-Knowledge-Base/blob/HEAD/AGENTS.md), [KB-INDEX.md](https://github.com/faheemkhaskheli9/Medical-Knowledge-Base/blob/HEAD/KB-INDEX.md), matching clinical reference files |
| Game design: core loops, difficulty, balance, progression, economies, game feel, level design, narrative, playtesting | [Game Design Knowledge Base](https://github.com/faheemkhaskheli9/Game-Design-KnowledgeBase) | [AGENTS.md](https://github.com/faheemkhaskheli9/Game-Design-KnowledgeBase/blob/HEAD/AGENTS.md), [INDEX.md](https://github.com/faheemkhaskheli9/Game-Design-KnowledgeBase/blob/HEAD/INDEX.md), then matching topics |
| Chemistry, molecular structure, stoichiometry, chemical properties, analytical measurement, computational chemistry, materials, research safety | [Chemistry Knowledge Base](https://github.com/faheemkhaskheli9/Physical-Sciences-Knowledge-Base/tree/main/chemistry) | [AGENTS.md](https://github.com/faheemkhaskheli9/Physical-Sciences-Knowledge-Base/blob/main/chemistry/AGENTS.md), [INDEX.md](https://github.com/faheemkhaskheli9/Physical-Sciences-Knowledge-Base/blob/main/chemistry/INDEX.md), then matching topics |
| Engineering (robotics, electrical, mechanical and related disciplines; draft models and planned domains) | [Engineering Knowledge Base](https://github.com/faheemkhaskheli9/Engineering-Knowledge-Base) | [Domain catalog](https://github.com/faheemkhaskheli9/Engineering-Knowledge-Base/blob/main/README.md); placeholders are not evidence |
| Mathematics, statistics, optimization, logic | [Mathematics-Knowledge-Base](https://github.com/faheemkhaskheli9/Mathematics-Knowledge-Base) | [INDEX.md](https://github.com/faheemkhaskheli9/Mathematics-Knowledge-Base/blob/main/INDEX.md); inspect draft status and sources |
| Experimental design, research methods, evidence synthesis, reproducibility | [Scientific-Research-Knowledge-Base](https://github.com/faheemkhaskheli9/Scientific-Research-Knowledge-Base) | [INDEX.md](https://github.com/faheemkhaskheli9/Scientific-Research-Knowledge-Base/blob/main/INDEX.md); inspect draft status and sources |
| Economics, governance, psychology, sociology and development | [Social-Sciences-Knowledge-Base](https://github.com/faheemkhaskheli9/Social-Sciences-Knowledge-Base) | [INDEX.md](https://github.com/faheemkhaskheli9/Social-Sciences-Knowledge-Base/blob/main/INDEX.md); inspect draft status and sources |
| Biology, genetics, molecular and cell biology, ecology | [Life-Sciences-Knowledge-Base](https://github.com/faheemkhaskheli9/Life-Sciences-Knowledge-Base) | [README.md](https://github.com/faheemkhaskheli9/Life-Sciences-Knowledge-Base/blob/main/README.md); inspect draft status and sources |
| Physics, astronomy, earth and materials science | [Physical-Sciences-Knowledge-Base](https://github.com/faheemkhaskheli9/Physical-Sciences-Knowledge-Base) | [README.md](https://github.com/faheemkhaskheli9/Physical-Sciences-Knowledge-Base/blob/main/README.md); inspect draft status and sources |
| Mathematics, statistics, numerical methods | [Mathematics Knowledge Base](https://github.com/faheemkhaskheli9/Mathematics-Knowledge-Base) | [INDEX.md](https://github.com/faheemkhaskheli9/Mathematics-Knowledge-Base/blob/main/INDEX.md) |
| Physics, astronomy, earth science, materials science | [Physical Sciences Knowledge Base](https://github.com/faheemkhaskheli9/Physical-Sciences-Knowledge-Base) | [Domain catalog](https://github.com/faheemkhaskheli9/Physical-Sciences-Knowledge-Base/blob/main/README.md) |
| Biology, genetics, ecology | [Life Sciences Knowledge Base](https://github.com/faheemkhaskheli9/Life-Sciences-Knowledge-Base) | [Domain catalog](https://github.com/faheemkhaskheli9/Life-Sciences-Knowledge-Base/blob/main/README.md) |
| Experimental design, research methods, reproducibility | [Scientific Research Knowledge Base](https://github.com/faheemkhaskheli9/Scientific-Research-Knowledge-Base) | [INDEX.md](https://github.com/faheemkhaskheli9/Scientific-Research-Knowledge-Base/blob/main/INDEX.md) |
| Economics, psychology, governance, social systems | [Social Sciences Knowledge Base](https://github.com/faheemkhaskheli9/Social-Sciences-Knowledge-Base) | [INDEX.md](https://github.com/faheemkhaskheli9/Social-Sciences-Knowledge-Base/blob/main/INDEX.md) |
| User-specific work, project decisions, CV, career and preferences **only when relevant and authorized** | [Personal Knowledge Base](https://github.com/faheemkhaskheli9/Personal-Knowledge-Base) (**private**) | `CONTEXT.md`, `INDEX.md`, then the minimum required files; only if access is granted |

The Personal KB is private. Its contents must not be reproduced, copied into public repos, or used to infer sensitive personal details unless the user's request requires them. If access is unavailable, skip it rather than guessing.

## Retrieval protocol

1. Classify the task and choose the smallest applicable set of KBs. Do **not** fetch all repositories by default. For mixed tasks, combine sources: for example, secure LLM deployments need AI + software engineering + cybersecurity; clinical AI adds the medical KB; chemical ML and scientific discovery add Chemistry for molecular identity, data conditions, measurement provenance and safety. Chemical evidence does not replace current clinical guidance or institutional laboratory authorization.
2. **In the current session**, fetch each applicable KB's instructions/index and the actual matched reference pages using the connected GitHub integration, or a public GitHub file URL if permitted. An index or memory alone is not the underlying evidence.
3. Follow the retrieved repo's rules, scope, links and source provenance. Prefer primary official sources for facts that change (model versions, licensing, vulnerabilities, APIs, regulatory rules, medication guidance, safety requirements). Check the item's date and reverify material stale facts.
4. Cite/link the actual files consulted; distinguish owner's notes and drafts from current verified evidence. If the KB is missing, unavailable, stale or conflicts with current primary sources, say so and use trustworthy alternatives. **Never claim you accessed a repo that you did not retrieve.**
5. Use live application source and git history as the authority for implementation state; knowledge bases are design/reference material and may be out of date.
6. Never put patient-identifiable information, secrets, unpublished private context or personal records in these public KBs. For cybersecurity, limit offensive instructions to authorized defensive/educational work.

## Paste into ChatGPT Project instructions

```text
When answering tasks relevant to my reference knowledge bases, begin with
https://github.com/faheemkhaskheli9/KnowledgeBase
and consult only the matching repositories in its catalog; for existing integrations:
https://github.com/faheemkhaskheli9/AI-Knowledge-Base/blob/main/CHATGPT-KB-ROUTER.md
- Full public catalog: https://github.com/faheemkhaskheli9/KnowledgeBase
- AI: https://github.com/faheemkhaskheli9/AI-Knowledge-Base
- Software engineering: https://github.com/faheemkhaskheli9/Computer-Science-Knowledge-Base/tree/main/software-engineering
- Engineering (draft models and planned domains): https://github.com/faheemkhaskheli9/Engineering-Knowledge-Base
- Security: https://github.com/faheemkhaskheli9/Computer-Science-Knowledge-Base/tree/main/cybersecurity
- Medical: https://github.com/faheemkhaskheli9/Medical-Knowledge-Base
- Game design: https://github.com/faheemkhaskheli9/Game-Design-KnowledgeBase
- Chemistry: https://github.com/faheemkhaskheli9/Physical-Sciences-Knowledge-Base/tree/main/chemistry
- Personal context (private, only when relevant and accessible):
  https://github.com/faheemkhaskheli9/Personal-Knowledge-Base

Read the matched repo's AGENTS/README and index files, then the relevant
full topics during this session. Use cross-domain KBs for overlapping work.
Cite the actual file paths read; validate changeable facts with current
authoritative primary sources. Never invent KB contents or imply a repository
was read if it was not. Keep private information private. If access is
unavailable, explain the limitation and continue with reliable sources.
For code work, check the live source, issues and tests before relying on notes.
```

## Access and persistence limitations

- A ChatGPT Project can hold these instructions for chats **inside that Project**. Memory/custom instructions can preserve the preference, but cannot enforce always-on repository reads.
- A connected GitHub integration needs permission to each repository, especially the private Personal KB. Public URLs are a read-only fallback where supported.
- Repository edits are **not automatically synchronized into every conversation**. Retrieve current files when needed. If GitHub access is not available in a session, say so.
