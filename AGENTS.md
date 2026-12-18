# AGENTS.md

Engineering rules for `popododo0720/open-conductor`.

## Scope & Public OSS Hygiene (BYOM/BYOS)

- Keep this repository 100% code, schemas, specs, tests, and OSS docs.
- Never commit concrete model names, hardware specs, private/loopback IP literals, credentials, datasets, or weights.
- Local runtime bindings belong only under `overlays/local/` (gitignored) or environment variable references (`${ENV_VAR}`).
- Never edit `popododo0720/factory`; coordinate only through versioned schemas under `contracts/` and documented integration interfaces.

## Code Quality & Comments

- Write Python 3.12+ code using the standard library in core modules; keep optional third-party libraries behind extras.
- Validate all external payloads (JSON, CLI args, files, env config) at module boundaries into immutable typed dataclasses and `NewType` IDs.
- Zero narrative or banner comments in `src/` and `tests/`. Only single-line OS, protocol, or safety constraints when strictly unavoidable.
- Keep functions small, single-purpose, and uniform across variants.

## Git Workflow & Verification

- Track all work in `tasks.md`. Follow 1 task = 1 PR; isolate parallel work in separate git worktrees.
- Verify stateful and concurrent subsystems (Vault, 3x Filter, UCB1 Router/Circuit Breaker, Canary Rollback) with `everystate@0.4.6` (`bunx everystate@0.4.6 -workers auto SPEC.tla` + `conform`).
- Run `./scripts/check.sh` locally before pushing, and ensure CI passes before squash-merging to `main`. Never force-push.
