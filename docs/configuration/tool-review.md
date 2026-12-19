# Local tool review

[简体中文](../zh/configuration/tool-review.md)

This experimental option lets a local client request a tool safety review with
Anthropic Messages. The loaded model makes a separate decision for each eligible
call. This is QwAda's own policy. Anthropic does not support non-Claude models
for [server review](https://code.claude.com/docs/en/auto-mode-classifier-billing#sessions-without-the-servers-checks).

## Try it

Use a trusted local project with the client and server on the same machine.
Add `--local-tool-review` to the server command or set `"local-tool-review": true`
inside the existing `server` object in the [configuration](index.md).
The default is off. Start a new Auto mode session. Check the Auto mode server
row in `/status` before and after a tool call. A blocked call should show
a QwAda reason. Remove the flag or setting and restart to turn review off.

## Policy and limits

- The client must send a single `dangerous_tool_use` safeguard with version 1
  classifier context and the matching September 3 or October 15, 2026 beta.
  The final streaming delta or complete message carries `safeguard_results`
  keyed by the original tool IDs. Without a recognized pair the usual response
  is unchanged. Other API formats do not request review.
- Eligibility covers selected local source and documentation reads, single
  edits, new files, and exact Bash or PowerShell commands such as `pwd`,
  `Get-Location`, `dotnet build` and `dotnet test`. See the
  [policy lists](../../serve/api/safeguards.py). Compound commands, protected
  paths, unsupported tools, and calls outside the primary workspace are flagged.
  Matching tool families with ask/deny rules and custom hard/soft denials are
  handled conservatively. A flagged action can be denied outright.
- Each eligible call gets a separate generation without tools or thinking.
  It sees the last user text without tool results, the working directory, and
  the proposed arguments. It does not inspect file contents, build scripts,
  or the full history. Build and test commands can execute project code.
  The same model can repeat a mistake. Keep manual review for untrusted work.
- The limits are eight calls, 16,000 characters each for task and serialized
  input, and a shared 20-second cancellation deadline. Missing context, invalid
  reviewer output, and timeouts cannot produce a favorable decision. Review
  requests share the inference queue and conversation cache. The original
  answer's reported token usage excludes internal reviews.
