# Prompt Index

[PROJECT_SPEC.md](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md) is the single canonical source of truth for all project specifications and prompts.

## Coding-Agent Build Prompts (Section 15)

Run sequentially, one milestone at a time:

| Prompt | Milestone / Scope | Location in `PROJECT_SPEC.md` |
| --- | --- | --- |
| Prompt 0 — Project architect | Repo assessment & architecture plan | [Section 15, Prompt 0](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md#L602-L633) |
| Prompt 1 — Repository foundation | Milestone 0: project skeleton | [Section 15, Prompt 1](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md#L635-L657) |
| Prompt 2 — Media ingestion | Milestone 1: catalog & ffprobe/ffmpeg | [Section 15, Prompt 2](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md#L659-L678) |
| Prompt 3 — Urdu ASR | Milestone 2: ASR adapters & evaluation | [Section 15, Prompt 3](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md#L680-L699) |
| Prompt 4 — Chart vision and OCR | Milestone 3: screen observations & review | [Section 15, Prompt 4](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md#L701-L720) |
| Prompt 5 — Trade event extraction | Milestone 4: structured events & merge | [Section 15, Prompt 5](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md#L722-L744) |
| Prompt 6 — Strategy knowledge base | Milestone 5: rules, conflicts & approval | [Section 15, Prompt 6](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md#L746-L764) |
| Prompt 7 — Strategy implementation | Milestone 6: deterministic strategy engine | [Section 15, Prompt 7](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md#L766-L787) |
| Prompt 8 — Backtesting and validation | Milestone 7: historical backtest & splits | [Section 15, Prompt 8](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md#L789-L808) |
| Prompt 9 — Video trade matching | Milestone 8: signal-to-video discrepancy | [Section 15, Prompt 9](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md#L810-L823) |
| Prompt 10 — Final audit | End-to-end research & safety audit | [Section 15, Prompt 10](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md#L825-L851) |

## Runtime LLM Extraction Prompts (Section 16)

Templates used by the extraction pipeline at runtime (to be stored/versioned under `prompts/` in later milestones):

- **A. Transcript cleanup:** [Section 16.A](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md#L860-L879)
- **B. Chart observation:** [Section 16.B](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md#L881-L895)
- **C. Trade event extraction:** [Section 16.C](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md#L897-L916)
- **D. Candidate rule extraction:** [Section 16.D](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md#L918-L941)
- **E. Contradiction analysis:** [Section 16.E](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md#L943-L960)
- **F. Strategy review:** [Section 16.F](file:///f:/trading-Bot%20using%20mayank%20strategy/PROJECT_SPEC.md#L962-L979)
