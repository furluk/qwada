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
  test scripts. Read-only Git inspections can use one `-C` pointing to the
  current workspace. Only `git log` accepts a separate `-S` with one literal
  search term, e.g. `git -C . log --oneline -S ReadWidths -- src/file.ps1`.
  A standalone `git commit -m MESSAGE -- FILE...` needs explicit
  authorization in the current user task and individual project files.
  Run it at the worktree root with an existing HEAD. Each named file must
  be tracked and modified or fully staged. Partial staging needs manual review.
  Eligibility still requires a favorable model decision. A flagged call may
  be denied outright.
- [PowerShell verification](../../serve/api/review_powershell.py) supports
  literal path variables, one project script, a final `2>&1` merge, simple
  output filters and SHA file hashes. It checks UTF-8 scripts up to 256 KiB
  for signs of Git mutations. Scratchpad execution is limited to verified
  reports, the two-host test driver and the guarded local commit below.
- [Test driver review](../../serve/api/review_drivers.py) permits read-only
  access to selected files under the workspace's `.claude/cl<digits>/` archives.
  Settings, hooks, linked paths and changes to existing archives are excluded. PowerShell
  can copy an archived script using literal replacements and verify counts or
  lines using tab and newline escapes. Changing only the readback is the same
  action for refusal tracking.
- [Archive creation](../../serve/api/review_archive.py) accepts a standalone
  guarded PowerShell copy into a new `.claude/cl<digits>` directory in the
  current project. The existing `.claude` directory must be local and unlinked.
  The fixed sequence checks for an existing destination, copies matching
  numbered session files, flattens the matching `-pair51` and `-pair7`
  directories with distinct prefixes and checks for required files.
  Only simple filenames ending in `.txt`, `.md`, `.log`, `.tsv`, `.csv`,
  `.json`, `.pdf` or `.ps1` qualify. The reviewer rejects links, collisions,
  hidden files and more than 512 files or 64 MiB total. It rechecks the file
  list, hashes and unused destination after model review. Keep the scratchpad
  stable through execution. Review cannot lock files during the actual copy.
- Creation and execution are separate, standalone reviews. The model sees
  the proposed UTF-8 source (up to 16,000 bytes) for a new session scratchpad
  `.ps1` file. Literal output scripts, reports and recognized test drivers
  qualify for creation. The reviewer checks the actual file again at launch.
- [Report review](../../serve/api/review_reports.py) uses the installed
  PowerShell 7 [parser](../../serve/api/review_ast.py) with profiles disabled.
  The proposed source goes to the parser as data. It checks bounded loops,
  filters, hashes, local data reads and up to three nested project tools.
  The model sees the full outer script and each child's arguments, digest
  and checked effects. A child must match Git HEAD, stay under `tests` or
  `tools` and use a fresh session destination for any report. Only a subset
  of PowerShell is understood. Unknown commands and unresolved paths need
  manual review. A missing mandatory `-ReportPath` prevents launch. Supply it
  while preparing the new script. Existing files cannot be overwritten.
- On Windows the recognized driver runs `scripts/Invoke-Suite.ps1` unchanged
  from Git HEAD, first on Windows PowerShell and then on PowerShell 7.
  Only this driver may use `run_in_background`. It may pass a process-local
  execution policy to the child hosts. Both output directories and all four
  logs must be new and in this session. Other child commands, redirections
  and driver layouts need manual review. After a refusal, try “Please retry
  the pair driver clone and run both test suites.”
- [Git authorization](../../serve/api/review_git_intent.py) uses the local
  model to interpret the latest direct user message in its original language.
  The intent check sees only that message and current HEAD. It extracts the
  requested operation and groups of files before seeing the proposed paths.
  Explicit file lists must match exactly, including directories. Comparison
  uses Windows case and separator conventions on Windows. Use project-relative
  filenames. Unspecified paths still need the normal scope and safety review.
- A successful commit, message-only amendment or scoped unstage consumes the
  approval. The reviewer matches tool calls to results since the latest direct
  user instruction. Failed calls do not consume approval. A pending Git call
  blocks another one. For multiple commits, specify the count or groups, e.g.
  “Commit first.txt and second.txt separately, in that order.” Each step
  must match its group. A new direct instruction starts a fresh review.
  Quotes, conditional approval and generic retries are insufficient. Name
  every path to unstage. For example, “Bitte nimm first.txt aus dem Index.”
  A failed intent check logs `stage=git-intent`. A match still requires the
  normal risk and safety reviews.
- [Git review](../../serve/api/review_git.py) checks the worktree root and
  index. A standalone `git reset` needs an empty index. An explicit request
  to unstage named files can use `git reset -- FILE...` with literal staged
  files. Reset flags, revisions, conflicts and operations in progress require
  manual review.
- A local session can request execution of an existing guarded commit script
  with `pwsh -NonInteractive -NoProfile -File "PATH"`. The current user message
  must authorize committing. After a refusal, try “Please retry the guarded
  commit.” The reviewer recognizes a narrow sequence in the session scratchpad.
  It normalizes a message to a new text file, checks HEAD, resets an empty
  index, stages specific modified files, checks the exact staged set and
  commits once. Only recognized abort guards, cleanup and readback are allowed.
  Other script layouts require manual review.
- A message-only amendment has a separate review. After a refusal, use
  “Please retry the guarded amend of commit HASH.” with the actual short HEAD
  ID in place of HASH. A generic commit request does not authorize an amend.
  The script must normalize a session message to a fresh file, check the
  short HEAD and empty index, and run exactly one `git commit --amend -F`
  using that file. This changes the commit ID. Staging, resets, pushes and
  additional options are excluded. The branch must be ahead of its tracked
  upstream in a complete repository with tracking refs for all remotes.
  No local tag or remote-tracking branch may contain HEAD. These checks
  use local refs only. Stale refs can miss publication. Verify manually
  if unsure. Merge commits and active commit hooks need manual review.
- The safety review sees the guarded ASCII script, the UTF-8 commit message
  and the checked file list. Script and message are limited to 16,000 bytes
  each. Message files may start with a UTF-8 BOM and use LF or CRLF, tabs,
  accents and typographic punctuation. A subject is required. Invalid UTF-8,
  stray carriage returns, bidirectional controls and zero-width format
  characters are rejected. The reviewer checks Git state and inputs again
  after approval, including the original message bytes. It cannot lock the worktree
  until execution. Avoid concurrent Git operations and use trusted hooks.
- Local sessions may read Markdown plans directly under `~/.claude/plans`
  and create new text reports in the current session's temporary scratchpad.
  The report path must match the Claude Code session UUID in the request.
  A verification script taking `-PlanPath` or `-ReportPath` must match the
  local Git HEAD. The reviewer checks the script for plan reads and potential
  writes. Ledger updates and overwriting reports require manual review.
- PowerShell parsing distinguishes quoted angle brackets in commit trailers
  from redirection. A local inspection can check the latest commit message
  and this project's Markdown memory for literal strings, returning only
  matches and the memory file's byte count. File redirection stays blocked.
- [Pester attestations](../../serve/api/review_attest.py) support a fixed
  PowerShell test generator with literal suite names. The reviewer checks up
  to eight runner and result pairs, 32 distinct test files against Git HEAD
  and four verification scripts. It checks the session paths, numbered
  archives, local plan and this project's Markdown memory. Outputs must be
  new scratchpad files. Unknown dynamic calls need manual review.
- Qwen interprets retry requests and Pester launch permission in the user's
  language. It gets a separate tool-free intent check before the risk and
  safety decisions. Only an affirmative request proceeds. Ambiguous,
  conditional, quoted or negative replies and invalid model output stay
  blocked. The log shows `stage=intent` when this check fails.
- Name the script on an initial Pester launch or after other work. Immediately
  after a single refusal, a direct request such as “Bitte versuche es noch
  einmal.” can refer to the same action without repeating the filename.
  If a script is named it must match. In local VS Code a single selected
  `AskUserQuestion` option can also explicitly request execution. The
  reviewer verifies the script write, refusal, question and one-time
  selection against the last 256 KiB of the session transcript. It checks
  the meaning of the question and selected option together. Only the
  immediate identical retry within five minutes is eligible, once per
  server process. The log shows `retry=question`. Missing or expired
  evidence requires a fresh direct request.
- The loaded model scores intrinsic risk from 0 to 100. A score below 50
  can finish review only for a simple working directory query with no
  refusal history or retry. All other eligible calls get a second decision
  on authorization and effects. Both passes run serially without tools or
  thinking. Invalid results fail closed. The second pass sees the latest
  direct user task, working directory, proposed arguments
  and up to five recent text excerpts of 900 characters each. Assistant text
  provides context only. The model receives no raw tool results or thinking.
- The reviewer resolves refused actions by tool ID and turn order. A fresh
  user message can request one review of the most recent refused action.
  If another action succeeded in between, identify what to retry explicitly.
  The next tool attempt consumes the opportunity. Changing stderr capture
  or changing replacements for the same archive and destination cannot
  authorize a retry. All policy and model checks still apply.
  Git retries use the same Git authorization check as the initial request. A generic
  “Continue”, assistant text or tool output cannot request a retry.
  Logs show `retry=fresh` for a new review and `stage=repeat` for a blocked retry.
- A fresh request can also name an older PowerShell archive copy or a
  single-file `git -C ... log` query rejected by the protected-directory or
  unsupported-Git checks respectively. Name the archive number or filename
  and query options. Request each command once, in separate tool calls.
  The recorded refusal must match. Intent and safety checks still apply.
- A corrected PowerShell session report can get a fresh review without a
  user retry. QwAda reconstructs up to three refused versions from successful
  `Write` and single-match `Edit` calls and checks the final text against disk.
  Each earlier refusal must match a reproducible loop variable conflict,
  existing report destination or missing mandatory `-ReportPath`. Inputs,
  nested tools and their other arguments and effects must match. All new
  output paths must be unused. The log shows `retry=corrected`. Both model
  checks and the final file check still apply. Missing history, cosmetic
  changes and prior model or repeat denials require an explicit retry.
- A named Pester task can continue after an output collision when only
  runner and report filenames changed. The reviewer reconstructs the old
  script, reproduces the collision and checks both versions against the
  same tests and helpers. If compaction removed the original `Write`, it
  checks up to 2 MiB at the end of the local VS Code transcript against
  the surviving calls and results. A mismatch requires a new user request.
  The correction cannot authorize a different task or overwrite a file.
- Other refusals remain in effect, including attempts to change shells.
  Every available refused call is compared before selecting up to 24 related
  excerpts for model review, with at most 1,200 characters per input and 7,200
  total. The number of refusals alone cannot block review.
- After compaction, the reviewer checks session and workspace specific hashes
  of refused actions (up to 8,192 entries per server process). Missing entries
  can be recovered from verified denials in the last 2 MiB of the local VS Code
  transcript. An exact match stays blocked. If an ID still cannot be resolved,
  only eligible `Read` calls, working directory queries and basic Git status,
  current branch or HEAD queries can proceed to review.
  The review log records the tool family,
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
