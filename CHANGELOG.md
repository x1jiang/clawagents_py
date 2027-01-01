# Changelog

## 6.20.110

- Add Claude Opus 5.6 and Sonnet 5.6 with adaptive thinking. Add Gemini Neon and Helium with extra-high thinking and support Helium's minimal setting for short tasks. Existing model defaults stay unchanged.
- Undo the last JSONL message by reading from the end and truncating the file. Earlier records retain their original bytes.

## 6.20.109

- Read bounded JSONL history from the end of the file. Zero-length history requests return no messages across backends.
- Serialize SQLite writes and repair duplicate message positions on session open. Zero or negative undo counts leave messages untouched.

## 6.20.108

- Preserve chat and turn identifiers in rewind snapshots. Allow clients to verify both before restoring files, including after a restart.

## 6.20.107

- Keep token count estimates warm across long transcript scans with bounded, partitioned eviction. Distinguish plain text from multimodal content and preserve exact token multipliers.
- Calculate the non-tool share of the compaction budget in linear time, preserving tool order and protected evidence.

## 6.20.106

- Update latency and decode throughput totals incrementally during long agent runs.
- Preserve literal PTY argument lists, interpret command strings with the shell, and decode split UTF-8 terminal output correctly.
- Send the Fast mode preview header for Claude Opus 5. Remove a redundant Gemini history cleanup pass and narrow sanitized content types at the SDK boundary.

## 6.20.105

- Add GPT-6.3 Astra to Context Observatory. The model profile allows 922,000 input and 128,000 output tokens, with long-context pricing above 272,000 input tokens.
- Enable opt-in Fast mode on direct OpenAI requests to `gpt-6.3-astra`. Tool calls use Responses. Existing model defaults are unchanged.

## 6.20.104

- **GPT-6+ forward-compatibility hardening (`providers/openai_provider.py`, `providers/llm.py`):** use delimiter-bounded media token exclusion (`_GPT6_MEDIA_TOKENS`) in `_is_gpt6_family()`, extend Responses-only tool routing and `none`/`minimal` → `low` effort clamping to future GPT-6+ reasoning models (preserving `gpt-6-sol`, `gpt-6-luna`, and `gpt-6.1-terra`), and add a generic `"GPT-6"` fallback label in `_responses_only_model_label()`.

## 6.20.103

- **OpenAI GPT-6.2 (`gpt-6.2-astra`, `gpt-6.2-sol`) & Healthcare variants (`gpt-6.2-astra-healthcare`, `gpt-6.2-sol-healthcare`, `gpt-6.1-sol-healthcare`):** omit `temperature` across all GPT-6+ reasoning models (`_is_gpt6_family`), route tool calls through the Responses API (`_GPT6_RESPONSES_ONLY_TOOLS`), clamp `none`/`minimal` reasoning effort to `low` while supporting `low`/`medium`/`high`/`xhigh`/`max`, add `1,050,000` input / `128,000` output / `272,000` long-context model profiles, enable direct OpenAI Fast mode for `gpt-6.2-astra` and `gpt-6.2-sol`, and add Context Observatory sidebar entries.

## 6.20.102

- **Gemini 4 Hydrogen (`gemini-4-hydrogen`, GA 2026-11-12):** add the `1,048,576` unified input / `65,536` synchronous output model profile (`budget_ratio=0.90`), map `xhigh` / `max` effort to `thinking_config={"thinking_level": "xhigh"}` (`google-genai>=3.3.0` on Python `>=3.11`, clamping cleanly to `"high"` on older SDKs), and clamp `"xhigh"` → `"high"` before prompt-block fallback to `gemini-3.8-flash` across sync and streaming calls.
- **Anthropic Claude Fable 5.2 (`claude-fable-5-2`, GA 2026-11-09) & Mythos 5.2 (`claude-mythos-5-2`):** add `1,000,000` input / `128,000` output profiles (`budget_ratio=0.85`, plus `128,000` output caps on Claude 5.x Fable/Mythos), normalize dotted-minor `claude-(fable|mythos|opus|sonnet|haiku)-X.Y` aliases, omit sampling parameters, keep adaptive thinking always on (`low`..`max`), enable `thinking-binding-controls-2026-08-01` (`drop_block`), and support native Bedrock (`us.` / `global.anthropic.claude-fable-5-2`) and Mantle (`anthropic.claude-fable-5-2`) model routing.
- **Direct Anthropic Fast mode (`speed="fast"`) & Context Observatory:** add `EngineConfig.anthropic_fast_mode`, `supports_anthropic_fast_mode(...)`, and `AnthropicProvider` wire support (`speed="fast"` on `anthropic>=2.0` and `extra_body["speed"]="fast"` on `0.95.x`) for `claude-fable-5-2`, `claude-mythos-5-2`, `claude-opus-5-5`, and `claude-opus-5` on direct `https://api.anthropic.com`, plus updated Context Observatory sidebar model/effort pickers.

## 6.20.101

- **Workspace-isolated Harness² rollouts & staging cleanup (`clawagents.trajectory.harness_substrate`):** `ClawAgentSubstrate.execute` passes `workspace=str(staging)` directly into `create_claw_agent` without mutating process-global `os.chdir()` during parallel rollouts; multi-task benchmark suites run with bounded concurrency (`asyncio.Semaphore(4)`) when `mode="parallel"`; explicit `run_dir` runs remove temporary `run_dir/staging/` directories on completion.
- **CLI Harness² experience reflection (`clawagents.__main__`):** `clawagents --adapt` wires `.clawagents/experience_library` (`ExperienceLibrary`) and `reflect=True` by default (with `--no-reflect` to opt out).
- **Subprocess & provider concurrency hardening (`clawagents.background`, `providers/fallback.py`, `trajectory/background_memory.py`, `tools/registry.py`):** close finished subprocess transports and clear `_process` handles in `BackgroundJobManager` to prevent GC event-loop warnings; serialize `_structured_json_schema` propagation across concurrent `FallbackProvider` calls via `_get_llm_control_lock`; support explicit `workspace` and round-accurate message-offset bounds in `background_memory`; and record external snapshot manifests under `.clawagents/snapshots_meta/`.

## 6.20.100

- **Workspace harness rollback (`clawagents.trajectory.harness_substrate`):** new `rollback_workspace_harness(...)` and `.rollback_manifest.json` snapshot metadata in `backup_and_apply_harness(...)` to restore prior workspace files, remove newly added skill/subagent files, prune empty added directories, enforce path-containment and symlink guards, and clear reused backup directories cleanly.
- **Multi-task Harness² benchmark suites (`harness_substrate.py`):** `optimize_workspace_harness(task: str | Sequence[str], workspace, *, tasks=...)` now evaluates candidate harnesses across multi-task suites and aggregates trajectories, deliverables, errors, confidence, and USD cost so optimizations avoid overfitting to a single prompt.
- **CLI Harness² workflow (`__main__.py`):** added `clawagents --adapt TASK [TASK ...]` (`--k`, `--adapt-mode`, `--max-usd`, `--apply`, `--no-adaptive-probe`, `--workspace`, `--json`) and `clawagents --rollback-harness BACKUP_DIR`.
- **Concurrent control-plane schema isolation & memory extraction (`structured_output.py`, `trajectory/background_memory.py`):** wired `invoke_structured_control` into `extract_background_memories` with aligned `{"memories": [...]}` prompts, serialized temporary `_structured_json_schema` attachment per `(llm, event_loop)` so parallel `INV`/`DOM` proposals never race or leak schemas onto shared worker LLMs, and preserved compatibility with minimal 1-argument `chat(messages)` stubs.

## 6.20.99

Harness² completion (distilled from `google-research/harness2`):

- **Substrate & end-to-end workspace optimizer (`clawagents.trajectory.harness_substrate`):** new `Substrate` protocol, `ClawAgentSubstrate` (`surface`, `preflight`, `materialise` with `{{token}}` interpolation, `execute` with `skip_memory=True` probe isolation, `read_trajectory`), `render_trajectory_markdown`, `compute_unified_diffs`, `backup_and_apply_harness`, and `optimize_workspace_harness(...)`.
- **Completion markers & resumable stages (`clawagents.trajectory.harness_runmark`):** `.adapt_complete` content-addressed runmarks (`tree_fingerprint`, `inputs_fingerprint`, `write_runmark`, `read_runmark`, `is_runmark_valid`, `prepare_clean_run_dir`) so interrupted PPC runs resume completed stages cleanly while wiping partial staging directories.
- **Budget ledger & ceilings (`clawagents.trajectory.harness_ledger`):** `HarnessLedger` (`expected_rollouts`, `expected_sessions`, duplicate-first `assert_identity()`, `max_usd` ceiling enforcement via `BudgetExceededError`, and adaptive-probe savings accounting where `rollouts_executed + rollouts_saved == rollouts_total`), exposed on `PPCResult.harness_ledger` while preserving `PPCResult.ledger` backward compatibility.
- **Evidence staging workspace (`clawagents.trajectory.harness_context`):** `materialize_evidence_workspace` builds structured `context/` directories (`task.md`, `source/`, `decisions/`, `rollouts/`, `deliverables/<label>/INDEX.md`, `harness/`, `library/`) with `deliverables_mode="contents" | "names"`.
- **Schema-constrained proposer & blind selector (`clawagents.trajectory.harness_surface`):** `proposal_json_schema`, `selector_json_schema`, and `parse_proposal_reply` alongside backward-compatible ```` ```choice ```` fence parsing.

Inference efficiency (distilled from `deepseek-ai/deepinfer`):

- **Adaptive probe short-circuiting (`harness_recursion.py`):** DSpark-inspired `adaptive_probe` + `score_rollout_confidence` deduplicates identical harness fingerprints and skips redundant `[DOM]` probes when `[INV]` matches base and base finishes cleanly above confidence threshold.
- **Step-quantized compaction watermarks (`graph/context_management.py`, `graph/turn_driver.py`):** `should_advance_compaction_watermark` advances micro-compact and soft-trim watermarks in discrete message steps (`6` / `8`) instead of every turn above 40% context usage, preserving prefix KV-cache reuse while honoring urgent budget overrides.
- **Overlapped post-step persistence (`graph/deferred_flush.py`, `graph/agent_loop.py`):** `DeferredStepFlush` (`DeferredRelease` pattern) overlaps `session_writer.write_usage` and `external_hooks.post_llm` I/O with the next LLM prefill wait, with deterministic `await drain()` before turn finalization.
- **Structured control-plane decoding (`structured_output.py`, `hooks/prompt_hook.py`):** `verdict_json_schema`, `choice_json_schema`, `local_engine_structured_args` (`deepinfer`, `vllm`, `sglang`), and `invoke_structured_control` (with automatic fallback if an endpoint rejects `response_format`).
- **Decode throughput & latency telemetry (`usage.py`, `stream_events.py`, `graph/turn_llm.py`):** per-call `elapsed_ms` and `decode_tokens_per_sec`, plus run-summary `avg_ttft_ms`, warmup-aware `steady_decode_tps`, `max_step_ms`, and `cache_hit_ratio`.

## 6.20.98

Security hardening. **Breaking for channel users:** messaging channels now refuse every sender until an allowlist is set.

- **Channels:** `clawagents serve` installs a deny-by-default sender gate. Set `TELEGRAM_ALLOWED_SENDERS`, `WHATSAPP_ALLOWED_SENDERS` or `SIGNAL_ALLOWED_SENDERS` to a comma-separated list of sender or conversation ids (`*` to accept anyone). Refused senders are logged once with their id. Debounced messages are batched per sender instead of per conversation, so a batch can no longer mix senders.
- **Gateway bind:** `clawagents serve` with channels configured no longer binds `0.0.0.0`; it uses the same loopback default and `GATEWAY_HOST` override as `start_gateway`, with the same no-auth warning.
- **Gateway origin check:** state-changing HTTP requests and `/ws` connections carrying an `Origin` header are refused unless the origin is in `GATEWAY_CORS_ORIGINS` or is the gateway's own loopback address. Requests without `Origin` are unaffected. API keys are compared in constant time.
- **CodeAct:** the AST gate rejects any underscore-prefixed attribute (previously dunders only) and bare `except:`; the tools proxy is read-only and no longer exposes the registry or `before_tool` as attributes, closing a permission-gate bypass. `timeout_s` is now enforced on the snippet's own execution time.
- **Seatbelt:** the profile is passed inline via `sandbox-exec -p` instead of being written to `<cwd>/.clawagents/seatbelt.sb`, which the sandbox itself could overwrite.
- **Bash validator:** classify by program basename (`/bin/rm`), look through `{ …; }`, `!` and `if`/`while` bodies, unwrap here-strings fed to a shell, block redirects into privileged config paths, treat `/.` and `../..` as root-like, and block or warn on a variable used as the program name.

Models (details and sources in [`docs/model-catalog-audit.md`](docs/model-catalog-audit.md)):

- Add **Gemini 4 Carbon** (`gemini-4-carbon`), **GPT-6 Cyber** (`gpt-6-cyber`, gated) and the hosted **Muse** family on the Meta Model API (`muse-spark-1.1/1.2/1.3` and Contributor tiers, `muse-wonder-1.0`, `muse-ember-1.0`) through a new `meta-api` provider profile (`MODEL_API_KEY`). A bare Muse id selects that profile; it never falls back to another vendor's key.

Harness² (from the reference implementation, github.com/google-research/harness2):

- New `clawagents.trajectory.harness_recursion`: the **Propose–Probe–Compose** loop that the existing surface/prompt/selection/library helpers were missing. `propose_probe_compose(...)` runs `parallel` (k bases, 2k INV/DOM candidates, k compositions) or `sequential` (k rounds, each building on the last checkpoint) at 4k rollouts / 3k edit stages, with omitted-is-inherited edits, `KEEP_BASE`, one retry carrying the rejection text, fallback to the parent tree, blind seeded selection among the compositions, a content-addressed proposer cache, a post-adoption reflection prompt and `record_experience`. Rollout and proposal are caller-supplied callables.
- `validate_harness_tree` now validates the hooks file (it was declared on `SurfaceSpec` but never checked) and can reject off-surface paths (`reject_off_surface`). `accept_or_repair_tree` accepts a `repair` callback with bounded attempts. Autotrigger descriptions are capped at 600 chars. `ExperienceLibrary` gains `retain_before` (a task sees only earlier tasks' entries), `context_dir`, and a harness inventory line in `INDEX.md`. `lint_task_prompt` flags measurement words in task text.

Structure:

- `providers/llm.py` (5,100 lines) is split into one module per provider family — `base`, `stream_retry`, `tool_convert`, `openai_provider`, `gemini_provider`, `anthropic_provider`, `bedrock_provider`, `factory` — layered without import cycles. `clawagents.providers.llm` remains the import path for every public and private name, and assigning a name on it (as tests and the VS Code sidecar's Gemini shim do) still reaches the implementation. No behaviour change; classes now report their new `__module__`.

Fixes found while clearing the type checker (mypy is now clean and runs in CI):

- **`web_fetch` over HTTPS never worked:** it passed `server_hostname=` to `http.client.HTTPSConnection`, which raises `TypeError`. It now dials the pinned IP and verifies the certificate against the real hostname.
- Bedrock streaming awaited a synchronous chunk callback (`TypeError`); `ToolResultCache(persist_denylist=True)` crashed; two `None` iterations in the Responses tool conversion.
- `openai_ssl_verify=False` is no longer silently ignored when only `httpx2` is installed (newer OpenAI SDKs), and the Context Observatory package imports without `httpx`.

Packaging — **breaking for gateway users:** `fastapi`, `uvicorn` and `plotly` are no longer installed with the core package. Install `clawagents[gateway]` for `clawagents --serve` / `clawagents.gateway`, and `clawagents[observatory]` (streamlit + plotly) for the Context Observatory dashboard; `clawagents[all]` includes both. Running `--serve` without the extra exits with the install command. `from clawagents.gateway import start_gateway` now works as documented (the package had no `__init__`).

Runtime robustness:

- **`execute` / `LocalBackend.exec`:** a command that leaves a background child holding its output pipe (`server & echo started`) no longer blocks until that child exits. The process's own exit is detected directly (asyncio's `Process.wait()` also waits for the pipes), output is drained for up to 1s, and a note is appended to stderr when the pipe was still held.
- **Cancellation kills the command:** `LocalBackend.exec` now kills the process group when the task is cancelled, not only on timeout. External hooks run in their own process group and are killed on timeout or cancellation.
- **Lane commands are cancellable:** cancelling the caller of `enqueue_command_in_lane` now cancels the running command (or removes it if still queued), and a cancelled command releases its lane slot. Previously the agent kept running after an SSE client disconnected, and a cancelled command could block a lane permanently.
- **WebSocket `chat.send`:** runs as a task so the socket keeps reading; a disconnect or a failed send cancels the turn. Ending a turn can no longer block on a full event queue.
- **Retried streams:** a stream retried after a mid-stream error no longer re-sends text already delivered. If the retry produces different text, an `assistant_reset` stream event tells consumers to discard the partial answer first.
- **bwrap:** the wrapper no longer creates an empty `.env` (or other placeholder) in the workspace; only secret files that exist are masked.
- `test_syntax_gate_catches_duplicate_js_syntax` skips when `node` is not installed.

## 6.20.97

- Adopt Harness² (*"Recursive Agent Harnessing for an Open World"*, arXiv:2610.14224) capabilities in `clawagents.trajectory` and `clawagents.skills`:
  - Add `harness_surface` with `SurfaceSpec`, recursive accept-or-repair harness tree validation (`validate_harness_tree`, `accept_or_repair_tree`), `.clawagents/skill-triggers.md` autotrigger enforcement (`autotrigger_skills`, `ensure_workspace_skill_trigger`), causal `<edits>` attribution (`EditAttribution`, `ExperienceEntry`) with non-confounded evidence gating, and per-domain `ExperienceLibrary` (`INDEX.md` + `harnesses/<task>/EXPERIENCE.md`).
  - Harden `SkillWorkshopScanner` and `SkillWorkshopService` to enforce frontmatter `name:` directory alignment, `.py` compilation checks, `SKILL.md` helper script existence checks across existing skill files, grader-verdict leakage guards, and collision-free rollback snapshots.
  - Separate `[INV]`, `[DOM]`, and `[WORKSPACE_FACT]` reflection dimensions in `trajectory.lessons` and `lesson_promotion` so workspace-specific facts remain in workspace memory rather than leaking into portable domain skills, while raising observation context to 1200 chars and enforcing normalized "cut-to-pay" deduplication.
  - Fix `compare_samples` / `best_of_n` empty-deliverable scoring bias (`TODO`/placeholder penalty and substantive deliverable bonus) and add blind anonymized deliverable selection (`select_best_candidate_blind`, `blind_select=True`).

## 6.20.96

- Add GPT-6.1 Terra model profile, reasoning, Fast mode, and Responses tool routing.
- Recognize provider overload messages without an HTTP status as retryable server errors.

## 6.20.89

- Add full model profile, effort, and request-building support for **Gemini 4 Argon** (`gemini-4-argon`, 1,048,576 input / 65,536 synchronous output tokens, `thinking_level` `low` / `medium` / `high`, rejected sampling parameters omitted) and **Claude 5.5** (`claude-opus-5-5`, `claude-sonnet-5-5`, and `claude-haiku-5-5`, 1,000,000 input / 128,000 output tokens, plus `long_context_threshold=100_000` on Haiku 5.5).
- Support `claude-haiku-5-5`, `claude-opus-5-5`, and `claude-sonnet-5-5` across direct Anthropic API, native AWS Bedrock (`bedrock-runtime`, including `us.`, `eu.`, `apac.`, `au.`, `jp.`, and `global.` inference profiles), and AWS Bedrock Mantle (`bedrock-mantle.<region>.api.aws/anthropic`).
- Omit rejected `temperature` / `top_p` / `top_k` sampling parameters across all Claude 5+ families (`fable`, `opus`, `sonnet`, `haiku`, including dotted `haiku-5.5` aliases). Keep adaptive thinking always on for `claude-opus-5-5` and `claude-sonnet-5-5` (`effort="none"` lowers effort to `"low"` without sending rejected `thinking: {"type": "disabled"}`), while `claude-haiku-5-5` sends `thinking: {"type": "disabled"}` when `effort="none"`.
- Recognize `au.` and `jp.` Bedrock geographic inference profile prefixes in `is_bedrock_model_id` and `resolve_model_profile`.

## 6.20.88

- Bridge GPT-6 Astra and GPT-6.1 Sol tool calls to Responses even when `wire_api="chat_completions"`; the OpenAI API rejects their Chat Completions function tools at every reasoning effort. A one-time warning names the reroute. Calls without tools keep the configured wire. Azure deployments keep their explicit wire and get the existing clear error.
- When an endpoint does not serve Responses, these tool calls fail with a clear error instead of falling back to Chat Completions.
- Live-verified all four GPT-6 models (Astra, Sol, Luna, 6.1 Sol) across default / `none` / `high` effort, Fast mode and Chat Completions configuration: 20/20 tool-calling agent runs pass.

## 6.20.87

- GPT-6 Astra now fails fast with a clear error when tools are requested over Chat Completions, and never falls back from Responses to Chat Completions with tools. The live API rejects Astra tool calls on Chat Completions at every reasoning effort (same contract as GPT-6.1 Sol).
- Stream retry warnings include the underlying error type and message.
- Exclude `.clawagents/` runtime state from the sdist.
- Live-verified GPT-6 Astra, Sol, Luna and GPT-6.1 Sol: tool-calling agent runs on default, `none`, `high` effort and Fast mode; Chat Completions tool runs for Sol and Luna.

## 6.20.86

- Add explicit OpenAI Fast mode (`fast_mode=True` on `create_claw_agent`) for supported direct OpenAI API models.
- Generalize tool-summary wording in completion handling.
- Exclude SQL source from ungrounded count checks while retaining checks for unsupported query results.
- Respect SQL-only requests when correcting unsupported counts instead of requiring query execution.
## 6.20.83

- Add GPT-6 family support (`gpt-6-astra`, `gpt-6-sol`, `gpt-6-luna`) on OpenAI with Responses API defaults, `1,050,000` context window, `128,000` output cap, and reasoning effort normalization (`none`..`max`).

## 6.20.82

- Refresh provider model catalogs and request compatibility across OpenAI, Anthropic, Gemini, xAI, AWS Bedrock, and Mantle; preserve Claude signed thinking blocks through tool turns and session restore. See [`docs/model-catalog-audit.md`](docs/model-catalog-audit.md).

## 6.20.81

- Add GPT-6 Astra support for OpenAI and AWS Bedrock Mantle, opt-in observation projection (`RunContext(observation_full_sends=1|2)`), and the paired efficiency benchmark CLI (`benchmarks/efficiency/README.md`).

## 6.20.80

- Agent efficiency updates: fuse edits with explicit follow-up commands through existing approvals/sandboxing, page artifact recall, preserve verified diagnostic evidence through compaction, carry run-scoped todos, and expose efficiency counters. See [`docs/efficiency.md`](docs/efficiency.md).

---

For `v6.20.77` and earlier releases, see [docs/changelog-archive.md](docs/changelog-archive.md).
