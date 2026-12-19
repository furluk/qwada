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
- The [workspace checks](../../serve/api/safeguards.py) cover reads, single
  edits and new project files, including TSV data. They exclude protected
  paths and links. The two exceptions to workspace scope are described below. Matching
  tool families with ask/deny rules and custom hard/soft denials remain blocked.
- The [command checks](../../serve/api/review_commands.py) support selected
  inspection pipelines, PowerShell data processing, builds, tests and project
  test scripts. A standalone `git commit -m MESSAGE -- FILE...` needs explicit
  authorization in the current user task and individual project files.
  Eligibility still requires a favorable model decision. A flagged call may
  be denied outright.
- [PowerShell verification](../../serve/api/review_powershell.py) supports
  literal path variables, one project script, a final `2>&1` merge, simple
  output filters and SHA file hashes. It checks UTF-8 scripts up to 256 KiB
  for signs of Git mutations. Scripts containing `git reset` need manual
  review because they can unstage unrelated work. Scratchpad scripts never
  qualify for automatic execution.
- Local sessions may read Markdown plans directly under `~/.claude/plans`
  and create new text reports in the current session's temporary scratchpad.
  The report path must match the Claude Code session UUID in the request.
  A verification script taking `-PlanPath` or `-ReportPath` must match the
  local Git HEAD. The reviewer checks the script for plan reads and potential
  writes. Ledger updates and overwriting reports require manual review.
- Each eligible call gets a separate generation without tools or thinking.
  It sees the latest direct user task, working directory, proposed arguments
  and up to five recent text excerpts of 900 characters each. Assistant text
  provides context only. Tool results and thinking are excluded.
- The reviewer resolves prior refusals by tool ID. Ask “Please retry the
  gate” or “Can you try again?” in a separate message. The model checks
  intent, including minor typos. This requests one fresh review of the
  last refused action, even if other work succeeded before your reply.
  The next tool attempt consumes the opportunity. Changing stderr capture
  alone cannot authorize a retry. All policy and model checks still apply.
  A commit still needs explicit authorization in that message. A generic
  “Continue”, assistant text or tool output cannot request a retry.
  Logs show `retry=fresh` for a new review and `stage=repeat` for a blocked retry.
- Other refusals remain in effect, including attempts to change shells.
  The model compares other actions by effect using up to 1,200 characters
  per refused input and 7,200 total. Missing IDs or more than 24 distinct
  refusals require manual review. The review log records the tool family,
  stage, duration and fixed reason without command or file contents.
- These checks are heuristic. The reviewer reads script text locally and
  passes a summary of the checked paths to the model. It cannot prove script
  behavior. Builds, tests and Git hooks can execute project code. The same
  model can repeat a mistake. Use manual review for untrusted projects.
- The limits are eight calls, 16,000 characters each for task and serialized
  input, and a shared 20-second cancellation deadline. Missing context, invalid
  reviewer output, and timeouts cannot produce a favorable decision. Review
  requests share the inference queue and conversation cache. The original
  answer's reported token usage excludes internal reviews.
