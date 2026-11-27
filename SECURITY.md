# Security Policy

## Scope & Guarantees

`assize` is a pure-computation mathematical library:
- `#![forbid(unsafe_code)]` enforced at compile time in the core Rust crate.
- Zero network calls, zero subprocess invocations, zero filesystem I/O, and zero telemetry.
- Strict input validation rejecting `NaN`, `Inf`, and out-of-domain probabilities/costs prior to evaluation.

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please report security or soundness issues privately via GitHub Security Advisories on [`david-engelmann/assize`](https://github.com/david-engelmann/assize/security/advisories).
