#!/usr/bin/env bash
# Build episode features in parallel: one headless Claude Code agent per Spec Kit feature folder.
#
#   video/run_agents.sh                       # every episode spec still in Draft, 8 agents at a time
#   video/run_agents.sh --parallel=4          # fewer at once
#   video/run_agents.sh specs/004-ep01-gpt2-block specs/005-ep02-three-budgets
#   video/run_agents.sh --dry-run             # print what would run
#   video/run_agents.sh --skip-permissions    # bypass all permission checks (not recommended)
#
# By default each agent may only read/edit files and run an allow-list of commands (python, ffmpeg,
# ffprobe, read-only shell tools, Spec Kit's check script); anything else is refused, never prompted.
#
# Each agent gets SPECIFY_FEATURE_DIRECTORY (its own feature, never persisted to .specify/feature.json)
# and VIDEO_EPISODES (so tests import only its episode). Logs: video/build/agents/<feature>.log
# Full renders share 4 render slots (video/tutor/slots.py), so agents can safely overlap.
# Success = spec Status Implemented AND video/out/episode_<KEY>.mp4 exists. A failed episode is retried once by a
# fresh agent that resumes from tasks.md; a second failure sets its spec Status to Blocked (spec FR-013).
# Blocked specs are not picked up again unless named explicitly on the command line.
# An agent that could not even start (claude CLI missing: exit 126/127) is a runner error, not an agent
# failure, so the spec is left as it was.
#
# Needs: bash, the claude CLI (Claude Code) on PATH, and python3 (or python).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PAR=8; DRY=0; SKIP=0; DIRS=()
for a in "$@"; do
  case "$a" in
    --parallel=*) PAR="${a#*=}" ;;
    --dry-run) DRY=1 ;;
    --skip-permissions) SKIP=1 ;;
    -*) echo "ERROR: unknown option $a (options: --parallel=N --dry-run --skip-permissions)" >&2; exit 2 ;;
    *) DIRS+=("${a%/}") ;;
  esac
done
case "$PAR" in ''|*[!0-9]*|0) echo "ERROR: --parallel needs a whole number >= 1, got '$PAR'" >&2; exit 2 ;; esac
PY="$(command -v python3 || command -v python || true)"   # stock Debian/Ubuntu ship only python3
if [ ${#DIRS[@]} -eq 0 ]; then
  for d in specs/0*-ep*; do
    grep -q '^\*\*Status\*\*: Draft' "$d/spec.md" 2>/dev/null && DIRS+=("$d")
  done
fi
[ ${#DIRS[@]} -eq 0 ] && { echo "nothing to build (no Draft episode specs)"; exit 0; }
mkdir -p video/build/agents

episode_key() { basename "$1" | sed -E 's/^[0-9]+-ep-?([^-]+)-.*/\1/'; }

prompt() {
  local dir="$1" key="$2" attempt="${3:-1}"
  if [ "$attempt" -gt 1 ]; then
    cat <<R
RESUME: a previous agent worked on this feature and did not finish. Read $dir/tasks.md (ticked tasks are done),
$dir/report.md if present, and the existing episode module; continue from the first unticked task and reuse the
existing work instead of starting over. Fix whatever made the last attempt fail.

R
  fi
  cat <<P
You are one of several agents building a narrated video course in parallel. Your feature is the Spec Kit
feature folder $dir (SPECIFY_FEATURE_DIRECTORY is set to it; VIDEO_EPISODES=$key).

Follow .claude/skills/speckit-implement/SKILL.md for this feature: read .specify/memory/constitution.md,
then $dir/spec.md, plan.md and tasks.md, and carry out every task in order, marking each [X] in tasks.md
as you finish it. Study video/episodes/ep00_foundations.py first: it is the approved reference for depth,
pacing, narration style and visuals.

VIDEO_EPISODES is already exported, so run plain commands (python -m pytest ..., python video/...)
without env-var prefixes; only python, ffmpeg, ffprobe, ls, cat, grep, head, tail, wc and mkdir are allowed.
Write files with the Write/Edit tools, not shell redirection.

The user has explicitly asked for this episode to be written, tested and rendered. Running the one-shot
commands in tasks.md (pytest with VIDEO_EPISODES=$key, video/make_episode.py $key --stills,
video/contact_sheet.py $key, the full video/make_episode.py $key render, ffprobe and ffmpeg frame grabs) is
part of the task; they are builds, not services. Never start servers, watchers or background daemons.

Create or edit ONLY: video/episodes/ep${key}_*.py (your module), files inside $dir, and generated files
under video/build/ep$key/ and video/out/episode_$key.*. Other agents are editing other files right now.
Never edit shared code, tests, other episodes, .specify/ or the guide. Use print(), never logging.
Look at every contact sheet with the Read tool before the full render. There is no human to answer
questions: make sensible decisions and record them in $dir/report.md. Finish by setting the spec Status
to Implemented and printing a five-line summary (duration, beats, words, animations, issues).
If you cannot finish, tick only completed tasks, set the spec Status to Blocked and write in report.md what
failed (command, error, last completed task).
P
}

finished() {   # spec Implemented and episode rendered
  grep -q '^\*\*Status\*\*: Implemented' "$1/spec.md" && [ -f "video/out/episode_$2.mp4" ]
}

mark_blocked() {
  local dir="$1" why="$2"
  "$PY" - "$dir/spec.md" <<'PY'
import re, sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
s = re.sub(r"^\*\*Status\*\*: .*$", "**Status**: Blocked", s, count=1, flags=re.M)
open(p, "w", encoding="utf-8").write(s)
PY
  printf '\n## Runner: Blocked (%s)\n\n%s\n' "$(date '+%Y-%m-%d %H:%M')" "$why" >> "$dir/report.md"
}

ALLOWED=(Read Edit Write "Bash(python:*)" "Bash(python3:*)" "Bash(ffprobe:*)" "Bash(ffmpeg:*)"
         "Bash(ls:*)" "Bash(cat:*)" "Bash(grep:*)" "Bash(head:*)" "Bash(tail:*)" "Bash(wc:*)" "Bash(mkdir:*)"
         "Bash(.specify/scripts/bash/check-prerequisites.sh:*)")

run_one() {
  local dir="$1" key log rc attempt
  key="$(episode_key "$dir")"
  for attempt in 1 2; do
    log="video/build/agents/$(basename "$dir").attempt$attempt.log"
    echo "[$(date +%H:%M:%S)] start $dir (episode $key, attempt $attempt)"
    SPECIFY_FEATURE_DIRECTORY="$ROOT/$dir" SPECIFY_FEATURE_NO_PERSIST=1 VIDEO_EPISODES="$key" \
      eval claude -p '"$(prompt "$dir" "$key" "$attempt")"' --tools "Bash,Read,Edit,Write" $PERMS > "$log" 2>&1
    rc=$?
    if [ "$rc" -eq 126 ] || [ "$rc" -eq 127 ]; then     # the agent never started: not the spec's fault
      echo "[$(date +%H:%M:%S)] RUNNER ERROR $dir: could not start claude (exit $rc; log: $log); spec left unchanged"
      return 1
    fi
    if finished "$dir" "$key"; then
      echo "[$(date +%H:%M:%S)] done  $dir exit=$rc rendered (attempt $attempt)"
      if mkdir video/build/review_sample.lock 2>/dev/null; then   # first finisher = the maintainer's review sample
        echo "$key $dir" > video/build/REVIEW_SAMPLE.txt
        echo "[$(date +%H:%M:%S)] REVIEW SAMPLE READY: episode $key -> video/out/episode_$key.mp4 (see $dir/report.md)"
      fi
      return 0
    fi
    echo "[$(date +%H:%M:%S)] FAILED $dir exit=$rc attempt $attempt (log: $log)"
  done
  mark_blocked "$dir" "Two agent attempts did not finish (last exit code $rc). Logs: video/build/agents/$(basename "$dir").attempt*.log"
  echo "[$(date +%H:%M:%S)] BLOCKED $dir"
  return 1
}

if [ "$DRY" = 1 ]; then
  for d in "${DIRS[@]}"; do echo "would run: $d (episode $(episode_key "$d"))"; done
  echo "--- prompt for ${DIRS[0]} ---"; prompt "${DIRS[0]}" "$(episode_key "${DIRS[0]}")"
  exit 0
fi
# Check before any work: without these every agent "fails" and its spec would be marked Blocked.
command -v claude >/dev/null 2>&1 || {
  echo "ERROR: the claude CLI (Claude Code) not found on PATH; install it or fix PATH. No spec was changed." >&2; exit 1; }
[ -n "$PY" ] || { echo "ERROR: neither python3 nor python is on PATH. No spec was changed." >&2; exit 1; }
if [ "$SKIP" = 1 ]; then
  PERMS="--dangerously-skip-permissions"
else
  PERMS="--permission-mode dontAsk --allowedTools"
  for t in "${ALLOWED[@]}"; do PERMS="$PERMS '$t'"; done
fi
echo "permissions: $PERMS"
mkdir -p video/build video/build/agents
rmdir video/build/review_sample.lock 2>/dev/null || true   # the first finisher of THIS run is the review sample
RUNLOG="video/build/agents_run.log"     # spec 018 FR-003 reads the review sample from here
exec > >(tee -a "$RUNLOG") 2>&1
export ROOT PERMS PY
export -f run_one prompt episode_key finished mark_blocked
printf '%s\n' "${DIRS[@]}" | xargs -P "$PAR" -I{} bash -c 'run_one "$1"' _ {}
echo "all agents finished"
"$PY" video/make_episode.py --list
