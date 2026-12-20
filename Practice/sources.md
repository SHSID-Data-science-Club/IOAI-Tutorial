# How to read the archive

**December 2026 snapshot.** A title opens either the source, a walkthrough notebook or an index card with links to the release. A paper counts as one entry unless its parts have separate rows. Some contest sites require an account or no longer distribute data. Multiple rounds sometimes reuse a task. This is a practice index, not a count of unique datasets.

## Where the links come from

- [IOAI 2024 downloads](https://ioai-official.org/2024-tasks/) include separate statement and solution ZIPs. [2024 on-site notebooks](https://github.com/IOAI-official/IOAI-2024), [2025](https://github.com/IOAI-official/IOAI-2025) and [2026](https://github.com/IOAI-official/IOAI-2026) provide the primary task and reference links. The 2025 GAITE credits mention Resonance Elf but the official repository does not include that task. The six 2026 GAITE problems share the individual statements and have separate hints. [Public 2026 datasets](https://huggingface.co/IOAI-official/datasets) may differ from the notebook layouts. Do not train on the released private splits.
- [IOAI Training by Jules Pondard / Artix](https://ioai.artix.tech/problems) supplies the international directory, topic metadata and ratings marked Artix in the CSV. The archive links to their cards for many national selections. [Open CU](https://github.com/open-cu/awesome-ioai-tasks) is useful for event calendars, mirrors and competitions that only release papers as a set.
- China NOAI round 2 uses [Jared Liw's 2024 notebooks](https://github.com/jaredliw/ioai-tsp-2025/tree/main/noai-china-2024) and Bohrium contest pages for 2025–26. [SOTA's checklist](https://checklist.sota-ai.org/) provides independent editorials, including all twelve China tasks. [China prelim resources](https://noaiclub.cn/resources) may require a sign-in. Singapore NOAI has separate [2025](https://github.com/AISGNUSNOAI/NOAI-2025) and [2026](https://github.com/AISGNUSNOAI/NOAI-2026) repositories. In the combined Singapore 2025 notebook, Q1 is regression, Q2 is clustering and Q3 is retrieval.
- **AICC** is the [AI Community Contest](https://aicc-official.org/contests). Rounds 0–12 are linked individually. See the [community notebooks](https://github.com/AI-Community-Contest/solutions) and [Ștefan Asandei's solution collection](https://github.com/AI-Community-Contest/contest-solutions) for alternative implementations and practice sets. Solved notebooks contain spoilers.
- **AIIC** is the [IAI²O AI Innovators Challenge](https://iai2o-official.org/tracks/ai-innovators). The eight Form A entries refer to the question paper already in this repository. Its provenance as an administered exam is unconfirmed. Treat it as practice. The accompanying study guide is not an official answer key.
- **USAAIO** includes individual paper questions and practical exercises. Use the [USAAIO site](https://www.usaaio.org/) to check the current rules. Scores, permitted packages and time limits change.

## How hard is a level 3?

Consider the first credible solution. A level 1 exercise practices a single operation. A level 2 problem usually works with a standard model. Level 3 asks you to combine techniques or build features. Level 4 typically needs custom validation, a specialized model or difficult data handling. Level 5 expects several experiments under tight constraints. A high leaderboard score can be much harder.

**Guide** means a local estimate. **Artix** means the source directory rating. **Estimate** (shown with ~) means a provisional level based on format, stage and task type when the source did not assign one. These are learning aids. They do not imply official rankings or measured solve rates. An editorial is a third-party explanation. A notebook may need competition files. A source card marked “See source” points on to solution material according to the directory. No guarantee of ongoing hosting.

## Add a task or fix a link

Edit [problems.csv](problems.csv) in UTF-8. Use a stable id and include the year and round in the event. Use a root-relative file path for a local asset, or an HTTPS link. Fill `kind` and `answer` for the main reference and `kind2` and `extra` for an alternative. Use `guide` for a teaching page. Preserve the upstream attribution and use your own descriptions. Then run from the repository root:

```sh
python tools/problem_bank.py
python tools/problem_bank.py --check
python tools/build_site.py
mkdocs build --strict
```

The CSV is the source of truth. The generator checks unique IDs, topics, levels, link pairs and local paths. It requires no API keys and makes no network requests. External links can change. Check a new link by hand before adding it.
