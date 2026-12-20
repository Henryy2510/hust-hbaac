#!/usr/bin/env bash
# Antigravity PreToolUse hook to block dangerous git commands in run_command
set -euo pipefail

INPUT=$(cat)

# Support both Antigravity (.toolCall.args.CommandLine) and Claude Code (.tool_input.command) payloads
if command -v jq >/dev/null 2>&1; then
  COMMAND=$(printf '%s' "$INPUT" | jq -r '.toolCall.args.CommandLine // .tool_input.command // empty')
else
  COMMAND=$(python3 -c 'import json,sys; d=json.load(sys.stdin); print((d.get("toolCall",{}).get("args",{}).get("CommandLine") or d.get("tool_input",{}).get("command") or ""))' <<< "$INPUT")
fi

if [ -z "${COMMAND:-}" ]; then
  printf '{"decision": "allow"}\n'
  exit 0
fi

DANGEROUS_PATTERNS=(
  "git push"
  "git reset --hard"
  "git clean -fd"
  "git clean -f"
  "git branch -D"
  "git checkout \."
  "git restore \."
  "push --force"
  "reset --hard"
)

for pattern in "${DANGEROUS_PATTERNS[@]}"; do
  if printf '%s\n' "$COMMAND" | grep -qE "$pattern"; then
    REASON="BLOCKED by git-guardrails: command matches dangerous pattern '$pattern'. Run this git operation manually if intended."
    if command -v jq >/dev/null 2>&1; then
      jq -n --arg reason "$REASON" '{"decision": "deny", "reason": $reason}'
    else
      printf '{"decision": "deny", "reason": "%s"}\n' "$REASON"
    fi
    exit 0
  fi
done

printf '{"decision": "allow"}\n'
exit 0
