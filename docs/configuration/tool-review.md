# Local tool review

[简体中文](../zh/configuration/tool-review.md)

QwAda can use PermiVox to review Claude Code tool calls in Anthropic Messages.
The reviewer uses the loaded model and the same inference queue and cache.
Internal reviews do not count toward the original response's reported token usage.
This experimental integration is off by default.

PermiVox is not published yet, so this feature cannot be used outside its own
development. This page will say where to get it once it is available.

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

## Desktop dashboard

Merge these fields into the existing server configuration and restart QwAda.

```json
{
  "server": {
    "local-tool-review": true,
    "permivox-backend": "embedded",
    "permivox-dashboard": true
  }
}
```

`embedded` ignores `PERMIVOX_EMBEDDED` and `PERMIVOX_URL`. The reviewer and
dashboard share the PermiVox data directory (`PERMIVOX_DATA` if set). QwAda
starts or reuses the local dashboard. It stays running when QwAda exits.
Use `--no-permivox-dashboard` to skip startup or `permivox stop-dashboard`
to stop an existing desktop instance.

The local QwAda web interface checks the pending count every two seconds.
**PermiVox** at the top of the page and **Open the dashboard** in **Settings**
open [Suggestions](http://127.0.0.1:8765/#suggestions) in a new
window. Both show only while the dashboard is switched on, the first only while it runs.
On Windows with the default data directory, copy the administrator key in a
private PowerShell session and paste it into the dashboard.

```powershell
Get-Content -Raw "$env:LOCALAPPDATA\PermiVox\admin.key" | Set-Clipboard
```

Use **Settings** to change enforcement, learning, Windows alerts and the daily
digest (09:00 local time by default). These changes take effect without a restart.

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
