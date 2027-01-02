#!/usr/bin/env bash
# Plan by default. The Vast CLI and its account credentials stay on this machine.
set -euo pipefail
umask 077

die() { printf 'glimmer: %s\n' "$*" >&2; exit 1; }
usage() {
    cat <<'HELP'
Usage: vast_glimmer_launch.sh [--dry-run | --execute] [--offer-id ID]
       [--max-budget-usd USD] [--out-dir DIR] [--ssh-key PATH] [--allow-internal-ssd]
The default plan queries credit and offers without renting anything.
Use GLIMMER_OUT_DIR or --out-dir to select a destination with 30 GiB free.
Use VAST_SSH_KEY or --ssh-key to select a non-interactive private key file.
The maximum planned cost is $18.00, including transfer and a $0.50 reserve.
HELP
}

MODE=plan
OUT=${GLIMMER_OUT_DIR:-}
SSH_KEY=${VAST_SSH_KEY:-}
OFFER=
BUDGET=18.00
H200_CAP=4.50
INTERNAL=0
DISK=200
IMAGE=pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel
QUANT_ARGS=()
while (($#)); do
    case "$1" in
        --execute) [[ $MODE != dry ]] || die "Conflicting modes"; MODE=execute ;;
        --dry-run) [[ $MODE != execute ]] || die "Conflicting modes"; MODE=dry ;;
        --allow-internal-ssd) INTERNAL=1 ;;
        --offer-id) OFFER=${2:?Missing offer ID}; [[ $OFFER =~ ^[1-9][0-9]*$ ]] || die "Invalid offer ID"; shift ;;
        --max-budget-usd) BUDGET=${2:?Missing budget}; shift ;;
        --max-h200-dph) H200_CAP=${2:?Missing H200 cap}; shift ;;
        --out-dir) OUT=${2:?Missing output directory}; shift ;;
        --ssh-key) SSH_KEY=${2:?Missing SSH key path}; shift ;;
        --quant-arg) QUANT_ARGS+=("${2:?Missing quantiser argument}"); shift ;;
        --help|-h) usage; exit 0 ;;
        *) die "Unknown option: $1" ;;
    esac
    shift
done
command -v python3 >/dev/null || die "Python 3 is required"
VAST=$(command -v vastai || true)
[[ -n $VAST ]] || VAST="${HOME}/.local/bin/vastai"
[[ -x $VAST ]] || die "Install the Vast CLI first"

# Resolve symlinks and check the actual mounted device, including APFS Data volumes.
# Planning must not create the destination or any temporary download.
destination() {
    python3 - "$OUT" "$INTERNAL" "${1:-30}" <<'PY'
import os, pathlib, plistlib, shutil, subprocess, sys

def inspect(path, explicit):
    path = path.expanduser().resolve()
    if any(c in str(path) for c in '\r\n"'):
        raise ValueError("Invalid destination")
    parent = next(p for p in (path, *path.parents) if p.exists())
    mount = next(p for p in (parent, *parent.parents) if p.is_mount())
    external = mount != pathlib.Path("/") and mount.stat().st_dev != os.stat("/").st_dev
    if sys.platform == "darwin" and external:
        info = subprocess.check_output(["diskutil", "info", "-plist", str(mount)], timeout=8)
        external = plistlib.loads(info).get("Internal") is False
    if not external and not (explicit and sys.argv[2] == "1"):
        raise ValueError("Refusing internal SSD / without --allow-internal-ssd")
    if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
        raise ValueError("Destination is not writable")
    free = shutil.disk_usage(parent).free
    if free < int(sys.argv[3]) * 2**30:
        raise ValueError("Insufficient space. Need " + sys.argv[3] + " GiB free")
    return free, str(path)

if sys.argv[1]:
    try:
        print(inspect(pathlib.Path(sys.argv[1]), True)[1])
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
else:
    candidates = []
    for volume in pathlib.Path("/Volumes").glob("*"):
        name = volume.name.casefold()
        if "time machine" in name or name.startswith("macintosh hd") or not volume.is_mount():
            continue
        try:
            candidates.append(inspect(volume / "Glimmer", False))
        except (ValueError, OSError, subprocess.SubprocessError):
            continue
    if not candidates:
        sys.exit("No writable external volume with 30 GiB free. Set --out-dir.")
    print(max(candidates)[1])
PY
}
OUT=$(destination)

# Do not capture, log or send the user record. Only the numeric credit leaves this pipe.
CREDIT=$("$VAST" show user --raw 2>/dev/null | python3 -c '
import json, sys
from decimal import Decimal
try:
    u = json.load(sys.stdin, parse_float=Decimal)
    credit = Decimal(str(u.get("credit", u.get("balance"))))
    if not credit.is_finite() or credit < 0:
        raise ValueError
    print(credit)
except Exception:
    sys.exit("Cannot establish available credit")
') || die "Credit lookup failed"

# The raw API quotes transfer per GB. $5/TB and $6/TB become 0.005 and 0.006.
# Quote the GPU without disk so storage is counted once. Recheck every field locally.
QUERY='verified=true rentable=true rented=false num_gpus=1 gpu_name in [H200,B200] reliability>=0.98 inet_down>=1000 disk_space>=200 inet_down_cost<=0.005 inet_up_cost<=0.006 storage_cost<=0.40 cuda_vers>=12.8'
rank_offers() {
    python3 -c '
import json, sys
from decimal import Decimal as D, InvalidOperation, ROUND_FLOOR

def number(value):
    n = D(str(value))
    if not n.is_finite() or n < 0:
        raise ValueError
    return n

try:
    credit, budget, disk = map(number, sys.argv[1:4])
except (ValueError, InvalidOperation):
    sys.exit("Invalid credit or budget")
if not D("0.50") < budget <= 18:
    sys.exit("The budget must exceed $0.50 and cannot exceed $18.00")
if credit < budget:
    sys.exit("Insufficient credit for the requested budget")
requested = sys.argv[4]
raw = json.load(sys.stdin, parse_float=D)
offers = raw.get("offers", []) if isinstance(raw, dict) else raw
ranked = []
for row in offers:
    try:
        oid = str(row["id"])
        if not oid.isdecimal() or int(oid) <= 0 or (requested and requested != oid):
            continue
        if row.get("verified", row.get("verification") == "verified") is not True:
            continue
        if row["rentable"] is not True or row.get("rented") or row.get("is_bid") or row["num_gpus"] != 1:
            continue
        gpu = row["gpu_name"]
        priority, minimum, price_cap = {"H200": (0, 140, number(sys.argv[5])), "B200": (1, 175, D("7.80"))}[gpu]
        ram = number(row["gpu_ram"])
        if ram > 4096:
            ram /= 1024
        price = number(row["dph_total"])
        if ram < minimum or not 0 < price <= price_cap or number(row["reliability"]) < D("0.98"):
            continue
        if number(row["inet_down"]) < 1000 or number(row["disk_space"]) < disk:
            continue
        if number(row.get("cuda_max_good", "12.8")) < D("12.8"):
            continue
        monthly = number(row["storage_cost"])
        down, up = number(row["inet_down_cost"]), number(row["inet_up_cost"])
        if monthly > D("0.40") or down * 1000 > 5 or up * 1000 > 6:
            continue
        storage = number(row.get("storage_dph", monthly * disk / 720))
        hourly = price + storage
        transfer = down * 66 + up * 13
        # Charge the detached watchdog grace interval within the ceiling too.
        capped = ((budget - D("0.50") - transfer) * 3600 / hourly).to_integral_value(rounding=ROUND_FLOOR)
        runtime = int(capped) - 180
        if runtime < 1200:
            continue
        worst = hourly * (runtime + 180) / 3600 + transfer + D("0.50")
        if worst > budget:
            continue
        ranked.append((priority, hourly, transfer, int(oid), gpu, storage, runtime, worst))
    except (KeyError, ValueError, TypeError, InvalidOperation):
        continue
if not ranked:
    sys.exit("No eligible offer within GPU, reliability, storage, transfer and budget limits")
_, hourly, transfer, oid, gpu, storage, runtime, worst = min(ranked)
print(oid, gpu, hourly, storage, transfer, runtime, worst)
' "$CREDIT" "$BUDGET" "$DISK" "$OFFER" "$H200_CAP"
}
PLAN=$("$VAST" search offers "$QUERY" --storage 0 --raw 2>/dev/null | rank_offers) || die "Offer search failed"
read -r OFFER GPU HOURLY STORAGE TRANSFER MAX_RUNTIME_SEC WORST <<< "$PLAN"
printf 'OFFER_ID=%s GPU=%s CREDIT_USD=%s MAX_BUDGET_USD=%s\n' "$OFFER" "$GPU" "$CREDIT" "$BUDGET"
printf 'HOURLY_USD=%s STORAGE_DPH=%s TRANSFER_USD=%s MAX_RUNTIME_SEC=%s\n' "$HOURLY" "$STORAGE" "$TRANSFER" "$MAX_RUNTIME_SEC"
printf 'CUSHION_USD=0.50 WATCHDOG_GRACE_SEC=180 PLANNED_MAX_USD=%s\n' "$WORST"
if [[ $MODE != execute ]]; then
    printf 'Dry run only. No instance created. Planned destination: %s\n' "$OUT"
    exit 0
fi

SCRIPT="$(cd "$(dirname "$0")" && pwd)/quantize_glimmer_vast.py"
[[ -r $SCRIPT ]] || die "Missing quantiser"
for tool in ssh scp; do command -v "$tool" >/dev/null || die "Missing $tool"; done
RUN_ID="glimmer-$(date -u +%Y%m%dT%H%M%SZ)-$(python3 -c 'import uuid;print(uuid.uuid4().hex[:12])')"
RUN="$OUT/$RUN_ID"
mkdir -p "$OUT"
[[ $(destination) == "$OUT" ]] || die "Output mount changed"
mkdir "$RUN"
mkdir "$RUN/target" "$RUN/dflash2"

# The random label also covers interrupted create responses with no contract ID.
# Never destroy unrelated jobs, even if another instance starts concurrently.
CONTROL=$(cat <<'PY'
import json, os, subprocess, sys, time
cli, label, action, contract, deadline = sys.argv[1:]

def call(*args):
    p = subprocess.run([cli, *args], stdin=subprocess.DEVNULL, capture_output=True, timeout=20, check=True)
    return p.stdout

def instances():
    raw = json.loads(call("show", "instances", "--raw"))
    rows = raw["instances"] if isinstance(raw, dict) else raw
    if not isinstance(rows, list) or any(not isinstance(r, dict) or "id" not in r for r in rows):
        raise ValueError("Cannot verify instance list")
    return rows

def owned(row):
    return str(row["id"]) == contract or row.get("label") == label

def active(row):
    return row.get("actual_status", row.get("status")) not in ("stopped", "exited", "destroyed")

if action == "preflight":
    if any(active(r) or owned(r) for r in instances()):
        sys.exit("Refusing to start with another active instance")
    sys.exit(0)
if action == "watchdog":
    try:
        os.setsid()
    except PermissionError:
        pass
    time.sleep(max(0, int(deadline) - time.time()))
    try:
        with open(contract, encoding="ascii") as f:
            contract = f.read().strip()
    except OSError:
        contract = ""
for attempt in range(12):
    try:
        ids = {contract} if contract.isdecimal() and attempt == 0 else set()
        if not ids:
            ids.update(str(r["id"]) for r in instances() if owned(r))
        for ident in ids:
            if ident.isdecimal():
                try:
                    call("destroy", "instance", ident, "-y", "--raw")
                except subprocess.SubprocessError:
                    pass
        rows = instances()
        if not any(owned(r) for r in rows) and (contract or attempt >= 3):
            running = sum(active(r) for r in rows)
            print("Owned instances: 0. Running instances:", running)
            sys.exit(0 if running == 0 else 2)
    except (ValueError, OSError, KeyError, subprocess.SubprocessError):
        pass
    time.sleep(min(10, 2 + attempt))
sys.exit("Could not verify destruction. Check the Vast dashboard now.")
PY
)
python3 -c "$CONTROL" "$VAST" "$RUN_ID" preflight "" 0
INSTANCE_ID=
WATCHDOG_PID=
RSH_WRAPPER=
cleanup() {
    rc=$?
    trap - EXIT
    trap '' HUP INT TERM
    if python3 -c "$CONTROL" "$VAST" "$RUN_ID" cleanup "$INSTANCE_ID" 0; then
        if [[ -n $WATCHDOG_PID ]]; then
            kill "$WATCHDOG_PID" 2>/dev/null || true
            wait "$WATCHDOG_PID" 2>/dev/null || true
        fi
        rm -f "$RUN/.known_hosts" "$RUN/.contract" ${RSH_WRAPPER:+"$RSH_WRAPPER"}
    else
        printf 'Check Vast now. Destruction not confirmed for %s (%s).\n' "$RUN_ID" "$INSTANCE_ID" >&2
        rc=1
    fi
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

START=$(date +%s)
DEADLINE=$((START + MAX_RUNTIME_SEC))
nohup python3 -c "$CONTROL" "$VAST" "$RUN_ID" watchdog "$RUN/.contract" "$((DEADLINE + 180))" \
    </dev/null >/dev/null 2>&1 &
WATCHDOG_PID=$!
kill -0 "$WATCHDOG_PID" || die "Could not arm local watchdog"

# Bound setup, SSH, downloads and verification by the same absolute clock.
bounded() {
    python3 -c '
import subprocess, sys, time
left = int(sys.argv[1]) - time.time()
if left <= 0:
    sys.exit("Runtime exhausted")
try:
    sys.exit(subprocess.run(sys.argv[2:], timeout=left).returncode)
except subprocess.TimeoutExpired:
    sys.exit("Runtime exhausted")
' "$DEADLINE" "$@"
}

# Only this explicit --execute branch can create a paid resource.
INSTANCE_ID=$(bounded "$VAST" create instance "$OFFER" --image "$IMAGE" --disk "$DISK" --ssh --direct \
    --label "$RUN_ID" --cancel-unavail --raw 2>/dev/null | python3 -c '
import json, sys
r = json.load(sys.stdin)
ident = str(r.get("new_contract", ""))
if not r.get("success", True) or not ident.isdecimal() or int(ident) < 1:
    sys.exit("Provisioning failed")
print(ident)
') || die "Could not confirm instance"
printf '%s\n' "$INSTANCE_ID" > "$RUN/.contract"
printf 'Instance %s. Local watchdog armed.\n' "$INSTANCE_ID"

# No client configuration, key files, tokens or agent forwarding on the remote.
SSH_OPTS=(-F /dev/null -o BatchMode=yes -o ForwardAgent=no -o ClearAllForwardings=yes
    -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3
    -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=\"$RUN/.known_hosts\"")
if [[ -n $SSH_KEY ]]; then
    [[ -r $SSH_KEY ]] || die "SSH key is not readable"
    SSH_OPTS+=(-o IdentitiesOnly=yes -i "$SSH_KEY")
fi
while :; do
    (( $(date +%s) < DEADLINE - 900 )) || die "No time left for setup and transfer"
    ENDPOINT=$(bounded "$VAST" ssh-url "$INSTANCE_ID" 2>/dev/null | python3 -c '
import re, sys, urllib.parse
url = urllib.parse.urlsplit(sys.stdin.read().strip())
if url.scheme != "ssh" or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", url.hostname or "") or not url.port:
    sys.exit(1)
print(url.hostname, url.port)
') || { sleep 5; continue; }
    read -r HOST PORT <<< "$ENDPOINT"
    REMOTE="root@$HOST"
    if bounded ssh "${SSH_OPTS[@]}" -p "$PORT" "$REMOTE" 'mkdir -p /workspace' </dev/null 2>/dev/null; then
        break
    fi
    sleep 5
done
bounded scp "${SSH_OPTS[@]}" -P "$PORT" "$SCRIPT" "$REMOTE:/workspace/quantize_glimmer_vast.py"
REMAINING=$((DEADLINE - $(date +%s) - 900))
((REMAINING > 0)) || die "Transfer reserve reached"
REMOTE_QARGS=""
if (( ${#QUANT_ARGS[@]} > 0 )); then
    REMOTE_QARGS=$(printf ' %q' "${QUANT_ARGS[@]}")
fi
if ! bounded ssh "${SSH_OPTS[@]}" -T -p "$PORT" "$REMOTE" \
    "timeout --kill-after=20s ${REMAINING}s bash -se --${REMOTE_QARGS}" <<'REMOTE_JOB'
set -euo pipefail
cd /workspace
export PATH="/opt/conda/bin:$PATH"
export MAX_JOBS=3
python -m pip install --disable-pip-version-check --no-cache-dir \
    'numpy>=1.26,<3' 'safetensors>=0.5' 'huggingface_hub[hf_xet]>=0.34,<2' \
    'tokenizers>=0.22,<1' 'pyarrow>=19' 'jinja2>=3.1.6' ninja
python -u quantize_glimmer_vast.py --work-dir /workspace/job --out-dir /workspace/artifact "$@"
REMOTE_JOB
then
    bounded scp "${SSH_OPTS[@]}" -P "$PORT" "$REMOTE:/workspace/artifact/eval_report.json" "$RUN/" || true
    die "Remote job failed or exceeded its time allowance"
fi

# Restrict both transfers and checksums to the fixed artifact set.
# Use resumable retries so a transient TCP blip never destroys a finished artifact.
RSH_WRAPPER=$(mktemp "${TMPDIR:-/tmp}/glimmer-rsh.XXXXXX")
{
    printf '#!/usr/bin/env bash\nexec ssh '
    printf '%q ' "${SSH_OPTS[@]}" -p "$PORT"
    printf '"$@"\n'
} >"$RSH_WRAPPER"
chmod 700 "$RSH_WRAPPER"

HAVE_RSYNC=0
if command -v rsync >/dev/null && bounded ssh "${SSH_OPTS[@]}" -p "$PORT" "$REMOTE" 'command -v rsync >/dev/null' </dev/null 2>/dev/null; then
    HAVE_RSYNC=1
fi

fetch_file() {
    local rel=$1 dst="$RUN/$1" remote_path="/workspace/artifact/$1"
    local attempt wait_sec=5 have remote_sz
    for attempt in 1 2 3 4 5; do
        [[ $(destination 15) == "$OUT" && -d $RUN ]] || die "Output mount changed"
        if (( HAVE_RSYNC )); then
            if bounded rsync -a --partial --inplace -e "$RSH_WRAPPER" "$REMOTE:$remote_path" "$dst"; then
                return 0
            fi
        else
            remote_sz=$(bounded ssh "${SSH_OPTS[@]}" -p "$PORT" "$REMOTE" "stat -c %s '$remote_path'" </dev/null 2>/dev/null || true)
            if [[ $remote_sz =~ ^[0-9]+$ ]]; then
                have=0
                [[ -f $dst ]] && have=$(wc -c < "$dst" | tr -d '[:space:]')
                (( have <= remote_sz )) || { rm -f "$dst"; have=0; }
                if (( have == remote_sz )); then
                    return 0
                fi
                if bounded ssh "${SSH_OPTS[@]}" -p "$PORT" "$REMOTE" "tail -c +$((have + 1)) '$remote_path'" </dev/null >> "$dst"; then
                    have=$(wc -c < "$dst" | tr -d '[:space:]')
                    (( have == remote_sz )) && return 0
                fi
            elif bounded scp "${SSH_OPTS[@]}" -P "$PORT" "$REMOTE:$remote_path" "$dst"; then
                return 0
            fi
        fi
        (( attempt < 5 )) || break
        printf 'Transfer retry %d/5 for %s in %ds...\n' "$attempt" "$rel" "$wait_sec" >&2
        sleep "$wait_sec"
        wait_sec=$(( wait_sec < 30 ? wait_sec * 2 : 30 ))
    done
    die "Failed to transfer $rel after 5 resumable attempts"
}

FILES=(target/config.json target/model.safetensors dflash2/config.json dflash2/model.safetensors
       dflash2/shortlist.safetensors eval_report.json allocation_plan.json)
for file in SHA256SUMS "${FILES[@]}"; do
    fetch_file "$file"
done
bounded python3 - "$RUN" "${FILES[@]}" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
expected = set(sys.argv[2:])
for line in (root / "SHA256SUMS").read_text().splitlines():
    digest, path = line.split("  ", 1)
    if path not in expected:
        sys.exit("Unexpected or duplicate checksum entry")
    expected.remove(path)
    h = hashlib.sha256()
    with (root / path).open("rb") as f:
        while buf := f.read(4 << 20):
            h.update(buf)
    if h.hexdigest() != digest:
        sys.exit("SHA256 mismatch for " + path)
if expected or not json.loads((root / "eval_report.json").read_text())["passed"]:
    sys.exit("Incomplete or unapproved artifact")
PY
printf 'SHA256SUMS verified. Repack locally with the original BF16 embedding shard available:\n'
printf 'lamq6 repack-glimmer %q %q --recipe stq --bf12-attn --lm-head-mode keep --bf16-embed-src <meta-bf16-shard-2> --drafter-src %q --shortlist-size 65536\n' \
    "$RUN/target" "$RUN/packed" "$RUN/dflash2"

