# Security Policy

## Intended Use

DocuMind AI is a local AI engineering portfolio
and research demonstration project.

It is not intended for production or public-facing
deployment without additional security controls.

## Implemented Controls

- External AI generation disabled by default.
- Explicit operator opt-in for external processing.
- External evidence metadata minimisation.
- Environment-based credential management.
- Restricted local environment file permissions.
- Localhost-only Docker port bindings.
- Non-root application containers.
- PDF upload size and format validation.
- Structured logging with restricted exception details.
- Document-scoped retrieval.
- Structured evidence and citation validation.
- 241 passing local regression tests; one separate database integration test.

## Known Dependency Vulnerability

Assessment date: 2026-12-23

- Package: Pillow 13.0.0
- Advisory: CVE-2026-137940
- Severity: Moderate
- Impact: Denial of service
- Dependency: Streamlit
- Status: Open; no patched release confirmed.

Reference:
https://github.com/advisories/GHSA-rr9w-vmjp-9cg9

No direct application imports of Pillow or ImageMath
were identified during source inspection.

Indirect dependency exposure has not been ruled out.

Mitigation: retain localhost-only operation and use
trusted demonstration inputs. Review and upgrade
the dependency when a compatible fix is available.

## Privacy and Data Handling

Document ingestion, embeddings and retrieval operate
locally. When external generation is explicitly
enabled, questions and selected document text may
be transmitted to the configured AI provider.

External processing permission is a global operator
setting, not document-level authorisation.

Do not submit personal, confidential or sensitive
research material without appropriate authorisation
and review of the provider's current terms.

Private documents, evaluation datasets, raw reports,
database backups and credentials must not be committed.

## Security Limitations

- No production authentication or tenant isolation.
- No guarantee against prompt injection.
- No automatic sensitive-content detection.
- No verified zero-retention provider arrangement.
- No guarantee of secure physical data erasure.
- Dependency and static analysis coverage is limited.
- No formal security certification or compliance claim.

## Reporting Security Issues

Report suspected vulnerabilities privately to the
repository maintainer. Do not include credentials,
private documents or sensitive personal information
in public issues.
