# Security and cost controls

**No key is needed.** Retrieval, page citations and number verification run offline with no
language model. Every published result was produced with no API key present.

**Written answers are off by default** (`SFA_LLM_ENABLED=0`). When turned on:

- the default endpoint is a local model server, which is free;
- a hosted endpoint is refused unless token prices are configured, because spend could not be capped otherwise;
- a per-run call cap and a monthly spend cap are checked before each request is sent, using the worst-case reply length;
- spend is recorded even if a stream is cut short;
- the key is read from the environment only, never written to disk or logs, and scrubbed from error messages.

**A model's output is never trusted on its own.** Figures are checked against the cited pages,
citations are checked against the pages actually retrieved, and `CALC:` lines are evaluated by a
parser that accepts arithmetic only, so text from a model or a document cannot execute code.

**Secrets cannot be committed by accident.** `.env` and key files are in `.gitignore`;
`scripts/check_secrets.py` blocks credential patterns as a pre-commit hook
(`sh scripts/install_hooks.sh`) and in CI, which uses no repository secrets.

**If a key is ever exposed:** revoke it at the provider first, then remove it from the code.
Deleting the commit is not enough.

**Data.** FinanceBench and the filings are downloaded by a script and are not stored in this repository.
