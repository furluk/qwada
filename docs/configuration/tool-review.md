# Local tool review

[简体中文](../zh/configuration/tool-review.md)

QwAda can use PermiVox to review Claude Code tool calls in Anthropic Messages.
The reviewer uses the loaded model and the same inference queue and cache.
Internal reviews do not count toward the original response's reported token usage.
This experimental integration is off by default.

## Setup

Use a trusted project with the client and server on the same machine. Install
the local PermiVox checkout in the Python environment that runs QwAda. For
sibling checkouts, run this command from the QwAda project root.

```sh
python -m pip install -e ../PermiVox
```

Enable `--local-tool-review` or set `"local-tool-review": true` inside the
`server` object in the [configuration](index.md). With review enabled the
server requires PermiVox at startup. Restart after changing the setting
or updating the library. Start a fresh Auto mode session and check the
Auto mode server row in `/status` before and after a tool call.

## Behavior

The [adapter](../../serve/api/safeguards.py) submits the original tool
arguments to PermiVox and returns `safeguard_results` on the final streaming
delta or the complete response. It preserves the `QwAda local review` prefix
for refusal history. Review requires a supported beta header and classifier
context. Other requests are unchanged.

See `docs/policy.md` in the PermiVox checkout for supported operations,
local file access, approval rules and limits. Builds, tests and Git hooks
can execute project code. Use manual approval for untrusted projects.

Run the adapter tests with the optional package installed.

```sh
python -m unittest serve.tests.test_safeguards
```
