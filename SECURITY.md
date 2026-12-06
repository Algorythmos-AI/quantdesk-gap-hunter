# Security

This repository is proprietary (see LICENSE). Its visibility is the owner's decision: it is temporarily public while
the desk is built, so nothing PRIVATE or RESTRICTED (host details, account facts, balances, key ids, course-derived
text) may be committed. It holds no credentials and must never hold one.

## Reporting

Report a suspected vulnerability or leak privately to the maintainers (`@Algorythmos-AI/maintainers`). Do not open a
public issue and do not put details in a commit message.

## Rules this code enforces

- Secrets are read only from files under `/run/secrets/` (compose file secrets). No environment variable or dotenv
  file is ever read for one, and no secret is printed, logged or returned except as a `SecretStr`.
- Account numbers come from the owner's config file, never from code. Tests use made-up numbers.
- Pages (Telegram, healthchecks.io) go through a scrubber that removes symbols, prices, amounts, URLs and account-like
  tokens, because a page leaves our hosts: Telegram keeps it on its servers and shows it on a locked phone. This engine
  has no egress and holds no Telegram token; it pages through the api's relay.
- HTTP clients refuse redirects and plain `http`.
- gitleaks runs in pre-commit; CI scans the image with Trivy and writes an SBOM.

## If a key is exposed

Only the owner holds and rotates keys. Tell the owner at once; they revoke the key at the broker and replace the
secret file. No agent or script handles the key.
