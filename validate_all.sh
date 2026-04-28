#!/usr/bin/env bash
# validate_all.sh
# ──────────────────────────────────────────────────────────────
# Loops through every subfolder in data/ and runs validate_dataset.py.
# Prints a colour-coded summary table at the end.
#
# Usage (run from repo root):
#   bash validate_all.sh
#   bash validate_all.sh --data data          # custom data root
#   bash validate_all.sh --data data/Town03*  # glob filter
# ──────────────────────────────────────────────────────────────

set -euo pipefail

# ── Colours ──────────────────────────────────────────────────
GREEN="\033[92m"
RED="\033[91m"
YELLOW="\033[93m"
CYAN="\033[96m"
BOLD="\033[1m"
RESET="\033[0m"

# ── Defaults ─────────────────────────────────────────────────
DATA_ROOT="data"
PYTHON=".venv/Scripts/python.exe"
VALIDATOR="scripts/validate_dataset.py"
SAMPLE=20       # frames sampled per folder by the validator

# ── Parse args ───────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case $1 in
        --data)   DATA_ROOT="$2"; shift 2 ;;
        --python) PYTHON="$2";    shift 2 ;;
        --sample) SAMPLE="$2";    shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# ── Sanity checks ─────────────────────────────────────────────
if [[ ! -f "$PYTHON" ]]; then
    echo -e "${RED}Python not found at $PYTHON${RESET}"
    echo "Set the correct path with:  bash validate_all.sh --python <path>"
    exit 1
fi

if [[ ! -f "$VALIDATOR" ]]; then
    echo -e "${RED}Validator not found at $VALIDATOR${RESET}"
    exit 1
fi

if [[ ! -d "$DATA_ROOT" ]]; then
    echo -e "${RED}Data root not found: $DATA_ROOT${RESET}"
    exit 1
fi

# ── Collect folders that look like datasets ───────────────────
# A valid dataset folder must contain both frames/ and annotations/
mapfile -t FOLDERS < <(
    find "$DATA_ROOT" -mindepth 1 -maxdepth 1 -type d | sort
)

VALID_FOLDERS=()
SKIPPED=()
for dir in "${FOLDERS[@]}"; do
    if [[ -d "$dir/frames" && -d "$dir/annotations" ]]; then
        VALID_FOLDERS+=("$dir")
    else
        SKIPPED+=("$dir")
    fi
done

echo ""
echo -e "${BOLD}${CYAN}============================================================${RESET}"
echo -e "${BOLD}${CYAN}       Phase 1 Dataset Validation -- All Runs              ${RESET}"
echo -e "${BOLD}${CYAN}============================================================${RESET}"
echo ""
echo -e "  Data root : ${CYAN}$DATA_ROOT${RESET}"
echo -e "  Python    : ${CYAN}$PYTHON${RESET}"
echo -e "  Folders   : ${#VALID_FOLDERS[@]} dataset(s) found"

if [[ ${#SKIPPED[@]} -gt 0 ]]; then
    echo -e "  Skipped   : ${YELLOW}${#SKIPPED[@]} folder(s) missing frames/ or annotations/${RESET}"
    for s in "${SKIPPED[@]}"; do
        echo -e "              ${YELLOW}>> $(basename "$s")${RESET}"
    done
fi
echo ""

if [[ ${#VALID_FOLDERS[@]} -eq 0 ]]; then
    echo -e "${RED}No valid dataset folders found in $DATA_ROOT.${RESET}"
    echo "Run collect_bev_dataset.py first."
    exit 1
fi

# ── Run validator on each folder ──────────────────────────────
PASS_LIST=()
FAIL_LIST=()
WARN_LIST=()
LOG_DIR=".validate_logs"
mkdir -p "$LOG_DIR"

TOTAL=${#VALID_FOLDERS[@]}
IDX=0

for dir in "${VALID_FOLDERS[@]}"; do
    IDX=$((IDX + 1))
    name=$(basename "$dir")
    log="$LOG_DIR/${name}.log"

    printf "  [%2d/%2d]  %-45s" "$IDX" "$TOTAL" "$name"

    # Run validator, capture output and exit code
    set +e
    "$PYTHON" "$VALIDATOR" --dir "$dir" --sample "$SAMPLE" > "$log" 2>&1
    EXIT_CODE=$?
    set -e

    # Check for WARN lines in the log (validator uses WARN for non-fatal issues)
    WARN_COUNT=$(grep -c "WARN" "$log" 2>/dev/null || true)

    if [[ $EXIT_CODE -eq 0 && $WARN_COUNT -eq 0 ]]; then
        echo -e "${GREEN}PASS${RESET}"
        PASS_LIST+=("$name")
    elif [[ $EXIT_CODE -eq 0 && $WARN_COUNT -gt 0 ]]; then
        echo -e "${YELLOW}PASS (${WARN_COUNT} warnings)${RESET}"
        WARN_LIST+=("$name")
    else
        echo -e "${RED}FAIL${RESET}"
        FAIL_LIST+=("$name")
        # Print the first FAIL line from the log for quick context
        FAIL_LINE=$(grep "FAIL" "$log" 2>/dev/null | head -1 | sed 's/\x1b\[[0-9;]*m//g' || true)
        if [[ -n "$FAIL_LINE" ]]; then
            echo -e "           ${RED}>> $FAIL_LINE${RESET}"
        fi
    fi
done

# ── Summary table ─────────────────────────────────────────────
echo ""
echo -e "${BOLD}${CYAN}------------------------------------------------------------${RESET}"
echo -e "${BOLD}  Summary${RESET}"
echo -e "${BOLD}${CYAN}------------------------------------------------------------${RESET}"
echo -e "  Total   : $TOTAL"
echo -e "  ${GREEN}Passed  : ${#PASS_LIST[@]}${RESET}"

if [[ ${#WARN_LIST[@]} -gt 0 ]]; then
    echo -e "  ${YELLOW}Warnings: ${#WARN_LIST[@]}${RESET}"
    for n in "${WARN_LIST[@]}"; do
        echo -e "    ${YELLOW}[!] $n${RESET}"
    done
fi

if [[ ${#FAIL_LIST[@]} -gt 0 ]]; then
    echo -e "  ${RED}Failed  : ${#FAIL_LIST[@]}${RESET}"
    for n in "${FAIL_LIST[@]}"; do
        echo -e "    ${RED}[x] $n${RESET}"
    done
    echo ""
    echo -e "  Full logs in: ${CYAN}$LOG_DIR/<folder>.log${RESET}"
    echo ""
    echo -e "${RED}${BOLD}  [x] Some datasets failed -- review logs before moving to Phase 2.${RESET}"
    echo ""
    exit 1
else
    echo ""
    echo -e "${GREEN}${BOLD}  [OK] All datasets passed -- ready for Phase 2.${RESET}"
    echo ""
    exit 0
fi
