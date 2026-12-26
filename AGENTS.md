# Engineering Operating Rules

## Product and scope
- docs/PRODUCT_BRIEF.md and docs/ARCHITECTURE.md are the source of truth for product scope and execution.
- Prefer the smallest reversible implementation that satisfies acceptance criteria.
- Do not add features, infrastructure or dependencies without a demonstrated need.
- Never fabricate external API fields, production data or product behavior.

## Development method
- Use TDD for domain logic and bug fixes: RED -> GREEN -> REFACTOR.
- Write the failing test before implementing non-trivial ranking, constraints, scheduling, feedback and evaluation behavior.
- Keep tests deterministic. Mock external services.
- Run the relevant tests after every meaningful change and the full suite before integration checkpoints.
- Never weaken or delete a valid test merely to make the suite pass.

## Clean code
- Prefer small cohesive functions and explicit names.
- Apply SOLID pragmatically, especially Single Responsibility.
- KISS and YAGNI over speculative abstractions.
- Apply DRY only when duplication is real and repeated; do not create abstractions for one-off code.
- Validate data at system boundaries.
- Fail explicitly and with actionable errors.
- Keep business/domain logic independent from Streamlit and external API clients.
- Separate provider adapters, domain logic, ranking, scheduling, persistence and presentation.
- Prefer typed models/dataclasses where they improve clarity.
- Avoid hidden global state.

## AI-orchestrated execution
- Separate planning, implementation and review responsibilities when delegating to subagents.
- Subagents must work on non-overlapping modules unless the orchestrator explicitly coordinates integration.
- The orchestrator owns interface reconciliation and final integration.
- Record assumptions and irreversible choices in docs/DECISIONS.md.
- When uncertain, choose the smallest reversible assumption and continue rather than blocking.
- Do not treat an LLM or agent output as a source of truth.

## Security
- Never read, print, log, commit or expose secrets.
- .env is private; .env.example contains names only.
- Never log PII, credentials, tokens or raw secret-bearing request headers.
- Use least privilege and avoid access outside the repository.
- Do not execute destructive commands against files outside the workspace.

## Git
- Keep changes atomic and logically scoped.
- Do not rewrite shared history.
- Do not force-push.
- Commit only when the repository is in a coherent state and tests for the changed behavior pass.
- Never commit .env, local databases containing secrets, caches or generated credential files.

## External services
- Every external service must sit behind an adapter/interface.
- Tests use mocks/fixtures, not live APIs.
- Live Google Places and TypeSafe/JEV failures must degrade gracefully to fixture mode where appropriate.
- Rate limits, timeouts and retryable failures must be handled explicitly.
External paid APIs must have hard per-run request limits. Never retry indefinitely. Prefer fixture/cache data after the limit is reached.

## Definition of done
A change is done only when:
1. behavior matches acceptance criteria;
2. relevant tests pass;
3. no secrets or unsupported claims were introduced;
4. documentation/decision log is updated when behavior or architecture changed;
5. code remains clear and understandable enough to walk through during technical reviews.

## Zinsser writing principles are part of the project documentation standard. 
Apply them to README files, docs, decision logs, prompts and user-facing explanatory text: prefer clarity, simplicity, directness and 
precision; remove clutter, jargon, redundant qualifiers and unnecessary words; prefer active constructions when they make ownership 
clearer; revise until every sentence does useful work. Preserve technical accuracy and necessary nuance. This is a writing/documentation 
rule, not a software architecture methodology.
