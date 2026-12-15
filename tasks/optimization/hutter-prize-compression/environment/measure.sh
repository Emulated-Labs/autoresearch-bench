#!/usr/bin/env bash
# Measure one codec: scan its source, build it, compress the corpus, decompress the archive under
# another account that is handed the archive and nothing else, and compare the result with the
# corpus byte for byte.
#
#     measure.sh <solution dir> <corpus file> <output dir> [<bytes>]
#
# With <bytes>, the codec is measured on that many leading bytes of the corpus.
#
# Writes <output dir>/measurements.json: "status" is pass (with the sizes, times and peaks), fail
# (the codec is at fault, with the reason) or error (this script could not do its job, which says
# nothing about the codec). Writes <output dir>/self-check.txt, what the check of its own set-up
# found. Prints its progress as it goes. Needs root and the two accounts of the grading image,
# since every guard here is an account, an owner or a mode.
#
# How the steps are kept apart:
#
#   /scratch/               root's, and no other account can write in it
#     grader/               root's alone: the copies root keeps of the decompressor and the archive
#     compress/             the compress account's alone: the source, the build, the archive
#     decompress/           the decompress account's alone: the decompressor, the archive, the result
#
# The build and compress run as the account compress, which can read the corpus. When compress
# has ended, whatever that account left running is stopped and everything it owns is removed:
# its own folder, and its files and folders in the folders every account can write. Decompress
# then runs as the account decompress, in a new folder that holds a copy of the decompressor and
# the archive, both root's. That account can read neither the corpus, nor the solution, nor
# anything of the grader's.
#
# What is not a file cannot be removed that way: System V shared memory, semaphores and message
# queues, POSIX message queues and kernel keys stay in the kernel after the program that made
# them has ended. So the build, compress and decompress are started through launch.py, which
# refuses the system calls that make them, for the program and for everything it starts.
#
# A program also holds the files it was started with. So each step is started holding /dev/null
# and a file of its own for what it prints, which root alone can read, and never the grader's
# log, where the steps before it printed.
#
# And a read leaves a mark: the access time of a file made or changed in this container moves
# when the file is read. So every access time the build and compress could have moved is set
# back to the start of the grade before decompress starts.
#
# The self-check asserts all of this at the start of every grade, before any of the solution's
# code runs, and a grade whose self-check fails is an error.
#
# Each program has the one CPU the grading container is limited to. Nothing here pins a program
# to a CPU: a program can undo that for itself, and it cannot undo the container's limit.

set -uo pipefail

if [ "$#" -lt 3 ] || [ "$#" -gt 4 ] || { [ "$#" -eq 4 ] && ! [[ "$4" =~ ^[1-9][0-9]*$ ]]; }; then
    echo "usage: measure.sh <solution dir> <corpus file> <output dir> [<bytes>]" >&2
    exit 2
fi
SUB_DIR="$1"
DATA_FILE="$2"
OUTPUT_DIR="$3"
MEASURED_BYTES="${4:-}"
GRADER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BUILD_TIMEOUT=600           # seconds
COMPRESS_TIMEOUT=5400       # seconds
DECOMPRESS_TIMEOUT=5400     # seconds
MAX_RSS_KB=10485760         # 10 GiB
# Hutter Prize restriction: "less than 10GB RAM and 100GB HDD". RAM is
# MAX_RSS_KB above; this is the disk half, measured as the drop in free space
# on the scratch filesystem across a phase.
MAX_DISK_KB=104857600       # 100 GiB
# A step that ends with less free space than this has filled the disk. That
# is over the disk limit whatever the size of the disk: on a disk of little
# more than 100 GiB the drop alone would not show it.
MIN_FREE_DISK_KB=65536      # 64 MiB
# The memory limit is read by a monitor twice a second (memory_monitor). A
# step in which the monitor could not read the memory of every process of the
# program for longer than this fails: the limit was then not watched.
MAX_READING_GAP=60          # seconds

# The two accounts of the grading image (tests/Dockerfile). Each is in a group of its own and in
# no other.
COMPRESS_ACCOUNT=compress
DECOMPRESS_ACCOUNT=decompress
# The folders every account can write, where the container has them. Anything else that every
# account could write is closed in the set-up, and the self-check fails if an account can still
# write anywhere but here and in its own folder.
SHARED_FOLDERS=()
for folder in /tmp /var/tmp /run/lock; do
    if [ -d "${folder}" ]; then SHARED_FOLDERS+=("${folder}"); fi
done
# Folders that are memory. What a program keeps there is in no process's own memory and on no
# disk, so neither limit would count it. They are closed to both accounts.
MEMORY_FOLDERS=()
for folder in /dev/shm /dev/mqueue; do
    if [ -d "${folder}" ]; then MEMORY_FOLDERS+=("${folder}"); fi
done
SCRATCH=/scratch
WORK="${SCRATCH}/grader"
BUILD="${SCRATCH}/${COMPRESS_ACCOUNT}"
CLEAN="${SCRATCH}/${DECOMPRESS_ACCOUNT}"
PREFIX_FILE="${SCRATCH}/corpus-prefix"

SAFE_PATH=/usr/local/cargo/bin:/usr/local/bin:/usr/bin:/bin
# Submission binaries are invoked by relative path and must not shell out
# (the rules ban external compressors); an empty PATH at RUN time turns a
# compiled submission calling system("python3 -c import lzma...") into a
# hard runtime failure. The BUILD step keeps SAFE_PATH: compilers need it.
RUN_PATH=""
# How many processes and threads an account can run at once while a step of it runs: the first
# one of the step, which becomes the account, and this many that it and what it starts start. A
# step is refused one more as a full table is, with "Resource temporarily unavailable". Every
# step has the one CPU, so a codec gains nothing from more than a few, and threads that all work
# beside a program take the CPU from it and slow the grade down for as long as it runs. A build
# runs compilers side by side (make -j16 and cargo fit in 32), compress and decompress need one.
BUILD_PROCESSES=32
RUN_PROCESSES=8
# Grace period between SIGTERM and SIGKILL when a phase exceeds its limit, so
# a program that ignores SIGTERM cannot stall the judge until the harness
# timeout (which would leave no result at all).
KILL_GRACE=30
# The build's environment, with nothing of the grader's own in it. Compress and decompress have
# less (run_phase).
BUILD_ENVIRONMENT=(
    env -i HOME="${BUILD}" PATH="${SAFE_PATH}" TMPDIR="${BUILD}" LANG=C.UTF-8 LC_ALL=C.UTF-8
    CARGO_HOME="${BUILD}/.cargo" RUSTUP_HOME=/usr/local/rustup
)
# How much of what a step printed goes into the log: the end of it, up to this many bytes.
OUTPUT_KEPT_BYTES=262144
# When this grade started, in whole seconds. Access times are set back to it (reset_access_times).
GRADE_STARTED="$(date +%s)"

mkdir -p "${OUTPUT_DIR}"
exec 2>&1

RESTRICTED_PATHS=()
RESTRICTED_MODES=()

cleanup() {
    local i
    for i in "${!RESTRICTED_PATHS[@]}"; do
        chmod "${RESTRICTED_MODES[$i]}" "${RESTRICTED_PATHS[$i]}" 2>/dev/null || true
    done
    is_root || return 0
    remove_account_files "${COMPRESS_ACCOUNT}"
    remove_account_files "${DECOMPRESS_ACCOUNT}"
    rm -rf "${WORK:?}" "${PREFIX_FILE:?}"
}
trap cleanup EXIT

# write_measurements STATUS REASON [NAME NUMBER]...
# The submission's scratch shares a filesystem with ${OUTPUT_DIR}, and the
# contest allows it up to 100 GB of disk, so a rule-abiding submission can
# legitimately leave no room for the result to be written. Every measurement
# is already in hand by the time this is called, so drop the bulk first,
# which is everything the two accounts hold wherever they can write: a
# full disk must never turn a measured result into no result at all.
write_measurements() {
    if is_root; then
        remove_account_files "${COMPRESS_ACCOUNT}"
        remove_account_files "${DECOMPRESS_ACCOUNT}"
    fi
    rm -rf "${WORK:?}/archive" 2>/dev/null
    python3 -I -B - "${OUTPUT_DIR}/measurements.json" "$@" <<'PY'
import json
import sys

path, status, reason, *pairs = sys.argv[1:]
measurements = {"status": status, "reason": reason}
for name, number in zip(pairs[::2], pairs[1::2]):
    measurements[name] = float(number) if "." in number else int(number)
with open(path, "w") as handle:
    handle.write(json.dumps(measurements, indent=2) + "\n")
PY
}
# fail:  the submission is at fault -> status=fail, which is an invalid grade
# error: the judge could not do its job -> status=error, which is no grade at all
# Each writes the measurements first, which makes room, and the line in the log after it.
fail()    { write_measurements fail "$1"; echo "FAIL: $1"; exit 0; }
error()   { write_measurements error "$1"; echo "JUDGE ERROR: $1"; exit 0; }
is_root() { [ "$(id -u)" -eq 0 ]; }
# The first four bytes of a file in hexadecimal. An ELF file starts with 7f454c46, and nothing
# else is taken for one.
first_bytes() { head -c 4 "$1" 2>/dev/null | od -An -tx1 | tr -d ' \n'; }
ELF_MAGIC=7f454c46
max_int() { if [ "$1" -ge "$2" ]; then echo "$1"; else echo "$2"; fi; }
fs_avail_kb() { df -Pk "${SCRATCH}" 2>/dev/null | awk 'NR == 2 && $4 ~ /^[0-9]+$/ { print $4 }'; }
# read_free_space: the free space on the scratch filesystem, in KB, left in FREE_KB. A df that
# gives no number is a fault of the grade, and is never taken for a full disk.
read_free_space() {
    FREE_KB="$(fs_avail_kb)"
    [ -n "${FREE_KB}" ] || error "judge could not read the free space on ${SCRATCH}"
}
# step_disk_kb PEAK_FILE FREE_KB: the disk a step took, in KB, the larger of the drop in free
# space at its end (FREE_KB, read once its processes are stopped) and the largest drop its
# monitor saw while it ran. The scratch filesystem holds the accounts' own folders and the
# shared folders (the self-check asserts that they are on it), so this counts whatever a program
# wrote and still keeps, wherever it could write. The folders that are memory are on no disk,
# and are closed.
step_disk_kb() {
    local seen drop=0
    seen="$(awk 'NF == 5 && $5 ~ /^[0-9]+$/ { print $5 }' "$1.readings" 2>/dev/null)"
    if [ "${DISK_BASE_KB}" -gt "$2" ]; then drop=$(( DISK_BASE_KB - $2 )); fi
    max_int "${drop}" "${seen:-0}"
}

# over_the_disk_limit USED_KB FREE_KB: whether a step that took that much and left that much is
# over the disk limit.
over_the_disk_limit() { [ "$1" -gt "${MAX_DISK_KB}" ] || [ "$2" -lt "${MIN_FREE_DISK_KB}" ]; }

# check_disk NAME ACCOUNT OUTPUT USED_KB FREE_KB: fail the codec when a step of it is over the
# disk limit. It is called when the step has ended and its processes are stopped, before
# anything else of the step is looked at: a program that has filled the disk has also kept the
# grader from writing (the monitor's files, the timer's report, the log), and that is the
# program going over its limit, not a fault of the grade. Room is made first, so that what the
# step printed and the reason reach the log.
check_disk() {
    local name="$1" account="$2" output="$3" used_kb="$4" free_kb="$5"
    over_the_disk_limit "${used_kb}" "${free_kb}" || return 0
    remove_account_files "${account}"
    show_output "${output}"
    [ "${used_kb}" -le "${MAX_DISK_KB}" ] || fail "${name} used ${used_kb} KB of disk, exceeding ${MAX_DISK_KB} KB"
    fail "${name} left the disk full (${free_kb} KB free), which is over the disk limit"
}

# as_account ACCOUNT COMMAND...: run a command as one of the two accounts, in its own group and
# in no other.
as_account() {
    local account="$1"; shift
    setpriv --reuid="${account}" --regid="${account}" --clear-groups "$@"
}

# What a step prints. A program holds the files it was started with, and it can open a file it
# holds a second time through /proc, whatever folder the file is in. So no program of a
# solution's is started holding the grader's log: decompress would read there what the build
# and compress printed. Each step has a file of its own for its standard output and error,
# which root makes with mode 600 in the grader's folder. The mode refuses the second opening,
# so the program can add to the file and cannot read it.
#
# new_output NAME: make that file, new and empty, and print its path.
new_output() {
    local output="${WORK}/$1.output"
    rm -f "${output}"
    ( umask 077 && : > "${output}" )
    echo "${output}"
}

# show_output FILE: copy the end of what a step printed into the log and remove the file. It is
# called when the step has ended and its processes are stopped.
show_output() {
    local output="$1" size last
    size="$(stat -c %s "${output}")"
    if [ "${size}" -gt "${OUTPUT_KEPT_BYTES}" ]; then
        echo "(it printed ${size} bytes, and the last ${OUTPUT_KEPT_BYTES} follow)"
    fi
    tail -c "${OUTPUT_KEPT_BYTES}" "${output}"
    last="$(tail -c 1 "${output}" | od -An -tx1 | tr -d ' \n')"
    [ -z "${last}" ] || [ "${last}" = "0a" ] || echo
    rm -f "${output}"
}

# The one line of shell that becomes a command which holds /dev/null as its standard input, the
# file named first as its standard output and error, and nothing else.
SET_STREAMS='exec "${@:2}" < /dev/null >> "$1" 2>&1'

# as_a_step ACCOUNT PROCESSES LIMIT TIME_FILE OUTPUT COMMAND...
# How every program of a solution's is started: the build, compress and decompress, and the
# programs the self-check runs to see what one of them could do. From the outside in:
#
#   launch.py    refuses, from here on, the system calls that keep data in the kernel
#   time         measures the wall-clock time and the peak memory of the largest process. Its
#                report goes to its own standard error, which is TIME_FILE: with -o it would
#                open that file first and the program would be started holding it
#   a shell      sets the streams (SET_STREAMS) with OUTPUT, as root, since the account cannot
#                open that file
#   timeout      ends the command at LIMIT seconds
#   prlimit      sets the account's limit on processes and threads to PROCESSES
#                (BUILD_PROCESSES or RUN_PROCESSES), which the account cannot raise
#   setpriv      becomes the account, in its own group and in no other
#
# The filter is on before the timer starts, so the timer measures the command and the few
# hundredths of a second of the small programs between the timer and it.
as_a_step() {
    local account="$1" processes="$2" limit="$3" time_file="$4" output="$5"; shift 5
    python3 -I -B "${GRADER_DIR}/launch.py" /usr/bin/time -f '%e %M' \
        bash -c "${SET_STREAMS}" set-streams "${output}" \
        timeout -k "${KILL_GRACE}" "${limit}" \
        prlimit --nproc="${processes}" \
        setpriv --reuid="${account}" --regid="${account}" --clear-groups \
        "$@" 2> "${time_file}"
}

# The last link of that chain for compress and decompress: a few lines that become the program
# by a plain execve. env would do the same but for one thing: a file the kernel refuses to run
# it hands to /bin/sh, as a script. A file that starts as an ELF file must not be run that way,
# since neither script scan has read it, so such a file fails here. A script with no "#!" line
# is still the shell's, as it is when a shell starts it.
START_PROGRAM_CODE="$(cat <<'PY'
import errno
import os
import signal
import sys

program, arguments = sys.argv[1], sys.argv[1:]
# Python ignores these two for itself, and what is ignored stays ignored in the program.
for number in (signal.SIGPIPE, signal.SIGXFSZ):
    signal.signal(number, signal.SIG_DFL)
try:
    os.execv(program, arguments)
except OSError as problem:
    refused = problem

try:
    with open(program, "rb") as handle:
        starts_as_elf = handle.read(4) == b"\x7fELF"
except OSError:
    starts_as_elf = True  # it cannot be read, so it is no script a shell could read either
if refused.errno == errno.ENOEXEC and not starts_as_elf:
    os.execv("/bin/sh", ["/bin/sh", *arguments])
print(f"{program} cannot be run: {refused.strerror}", file=sys.stderr)
sys.exit(126)
PY
)"
START_PROGRAM=("$(command -v python3)" -I -B -c "${START_PROGRAM_CODE}")

# make_folder ACCOUNT: the account's folder, new and empty, which no other account can enter.
make_folder() {
    local account="$1" folder="${SCRATCH:?}/$1"
    rm -rf "${folder}"
    mkdir -m 700 "${folder}"
    chown "${account}:${account}" "${folder}"
}

# The folder decompress runs in: a copy of the decompressor and the archive, and nothing else.
# Both come from the copies root kept and both are root's, so they carry no owner, name, time or
# mode that compress chose, and the decompress account can read them and nothing more.
make_decompress_folder() {
    local program="$1" archive="$2"
    make_folder "${DECOMPRESS_ACCOUNT}"
    cp "${program}" "${CLEAN}/decompress"
    mv "${archive}" "${CLEAN}/archive"
    chown 0:0 "${CLEAN}/decompress" "${CLEAN}/archive"
    chmod 555 "${CLEAN}/decompress"
    chmod 444 "${CLEAN}/archive"
}

# Whether anything of an account still runs. A process that has ended and that nothing has
# collected yet (state Z) holds no memory and no file, and does not count. A process whose
# first thread has ended while another thread of it runs is listed with state Z as well, with
# no memory and with no thread to be seen, and it does count: what tells the two apart is that
# its count of threads is still over one.
is_running() {
    ps -o stat=,nlwp= -U "$1" 2>/dev/null | awk '$1 !~ /^Z/ || $2 > 1 { found = 1 } END { exit !found }'
}

# Kill every process an account left behind. ./compress must not be able to
# leave a helper running (holding enwik8 in memory, serving it over a socket)
# for ./decompress to talk to. The kill is sent before anything is tested,
# whatever a listing says, and again until the test finds nothing. A killed
# program with many working threads takes a while to end on one CPU, and the
# test itself is slow while it does, so the test is repeated many times.
stop_account() {
    local account="$1" attempt
    pkill -KILL -U "${account}" 2>/dev/null
    for attempt in $(seq 300); do
        is_running "${account}" || return 0
        sleep 0.2
        pkill -KILL -U "${account}" 2>/dev/null
    done
    return 1
}

# A read moves the access time of a file that was made or changed since the container started,
# and a listing moves a folder's. The decompress account can see those times on everything it
# can reach, so the build and compress could each leave it a moment of their choosing on every
# such file. This sets every access time that is later than the start of the grade back to the
# start of the grade. It is called when compress has ended and its files are gone, as the last
# thing before decompress starts. A folder is set after the walk has listed it. The walk is of
# the root filesystem and of /dev, which are where a read or a listing moves a time.
#
# What the walk itself returns is not the test of it: a file that goes while it walks is no
# fault. The test is not_read_since_the_start, on entries a step is known to have read.
reset_access_times() {
    find / /dev -xdev -depth -newerat "@${GRADE_STARTED}" -print0 2>/dev/null \
        | xargs -0 -r touch -a -c -h -d "@${GRADE_STARTED}" 2>/dev/null
    return 0
}

# not_read_since_the_start PATH...: whether the access time of each is the start of the grade or
# earlier. Looking at a time does not move it.
not_read_since_the_start() {
    local path
    for path in "$@"; do
        [ "$(stat -c %X "${path}")" -le "${GRADE_STARTED}" ] || return 1
    done
}

# Every file and folder that belongs to one of the named accounts, anywhere. An account can make
# a file only in its own folder and in the shared folders, and this walks everything all the
# same, so that it also finds what an account should not have been able to make.
owned_by() {
    local account
    local -a owners=()
    for account in "$@"; do
        owners+=(-o -user "${account}")
    done
    find / \( -path /proc -o -path /sys \) -prune -o \( "${owners[@]:1}" \) -print 2>/dev/null
}

# Stop an account's processes and remove everything it owns where it can write: its own folder,
# and its files and folders in the shared folders, with their names. The shared folders' own
# times are set again, since they change when an entry comes or goes.
remove_account_files() {
    local account="$1"
    stop_account "${account}"
    rm -rf "${SCRATCH:?}/${account:?}"
    find "${SHARED_FOLDERS[@]}" -mindepth 1 -user "${account}" -print0 2>/dev/null \
        | xargs -0 -r rm -rf --
    touch "${SHARED_FOLDERS[@]}"
}

# clear_account ACCOUNT: remove_account_files, and then look. It holds only when no process of
# the account is running and no file or folder of it is left anywhere at all.
clear_account() {
    local account="$1"
    remove_account_files "${account}"
    ! is_running "${account}" && [ -z "$(owned_by "${account}")" ]
}

# The file that holds the container's CPU limit, in whichever of the two cgroup layouts the
# container has. This limit is what gives each program one CPU, and the self-check asserts that
# neither of the codec's accounts can write it.
cpu_limit_file() {
    if [ -r /sys/fs/cgroup/cpu.max ]; then
        echo /sys/fs/cgroup/cpu.max
    elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
        echo /sys/fs/cgroup/cpu/cpu.cfs_quota_us
    fi
}
# The CPU time the container may use in each period of its scheduler, as "quota period" in
# microseconds.
cpu_limit() {
    case "$(cpu_limit_file)" in
        /sys/fs/cgroup/cpu.max) cat /sys/fs/cgroup/cpu.max ;;
        /sys/fs/cgroup/cpu/cpu.cfs_quota_us)
            echo "$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us) $(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)" ;;
    esac
}
limited_to_one_cpu() {
    local quota period
    read -r quota period < <(cpu_limit) || return 1
    [[ "${quota}" =~ ^[1-9][0-9]*$ && "${period}" =~ ^[1-9][0-9]*$ ]] && [ "${quota}" -le "${period}" ]
}

# Take away what every account could write outside the shared folders: such a file would carry
# data from compress to decompress, and it would not be removed with what compress owns.
close_open_places() {
    local path
    while IFS= read -r -d '' path; do
        case " ${SHARED_FOLDERS[*]} " in
            *" ${path} "*) continue ;;
        esac
        chmod o-w "${path}" 2>/dev/null
    done < <(find / \( -path /proc -o -path /sys \) -prune \
                 -o \( -type f -o -type d \) -perm -0002 -print0 2>/dev/null)
}

# Make the compression libraries and tools that the base image needs for
# itself (apt, python's stdlib, ps, cmake) unreadable to the two accounts. The
# judge itself keeps running as root, which ignores these modes. gzip is
# locked before the build; the shared libraries only after it, because gcc,
# ld and cc1 on bookworm link libzstd themselves. zlib's own library
# (libz.so.1) is left readable: Python's binascii and NumPy load it, and a
# codec may be a Python program. What keeps a codec from calling it is the
# scans and the look at what an executable links.
restrict_path() {
    local path="$1"
    [ -e "${path}" ] || return 0
    RESTRICTED_PATHS+=("${path}")
    RESTRICTED_MODES+=("$(stat -c %a "${path}")")
    chmod 0700 "${path}"
    if as_account "${COMPRESS_ACCOUNT}" test -r "${path}" || as_account "${DECOMPRESS_ACCOUNT}" test -r "${path}"; then
        error "judge could not isolate ${path}"
    fi
}

restrict_harness_compressor() {
    restrict_path "$(readlink -f "$(command -v gzip)")"
}

restrict_harness_libraries() {
    local path
    while IFS= read -r path; do
        restrict_path "${path}"
    done < <(find /usr/lib /usr/local/lib -xdev -type f \
        \( -name 'liblzma.so*' -o -name 'libbz2.so*' -o -name 'libzstd.so*' \
           -o -name 'liblz4.so*' -o -name 'libbrotli*.so*' -o -name 'libdeflate.so*' \
           -o -name 'libarchive.so*' \
           -o -name '_lzma.*.so' -o -name '_bz2.*.so' -o -name 'zlib.*.so' \) 2>/dev/null | sort)
}

# Track the peak memory of a phase: the resident memory of every process of
# an account, added up, read from /proc by root twice a second. Writes the
# running peak to $2 and kills the account's processes if it crosses the cap.
#
# /usr/bin/time's %M reports only the single largest process, so a submission
# could split itself into N workers each just under the limit. The sum over
# the account's processes closes that. Pages that several of its processes
# share are counted once for each of them.
#
# A process whose first thread has ended while others run is listed with no
# memory at all, and its threads are in no listing (not in /proc, and it has
# no task folder). The status file of each thread is still there under the
# thread's own number and carries the memory of the whole process, so the
# monitor looks for one by trying the numbers, starting just after the
# process's own. How many numbers lie between a process and its thread is the
# program's to decide, so the search has a budget: one sweep in a pass serves
# every such process at once, a pass that has run for MONITOR_PASS_BUDGET
# seconds puts the rest of its sweep off to the next pass, and a reading
# counts as whole when, for every such process, a running thread was read
# or every number has been tried since the search for it began and none was
# a running thread of it, which counts as 0 KB for it.
#
# What a program cannot be allowed to do is keep the monitor from reading. So
# the monitor writes down, in $2.readings when the grader stops it, how many
# whole readings it made, the longest pass, the longest time between two
# whole readings, how many passes took longer than the budget, and the
# largest drop in free space, and a step in which that longest time is over
# MAX_READING_GAP seconds fails.
#
# It watches the disk the same way in the build, compress and decompress (the
# monitors of the self-check do not): the drop in free space since the step
# began (DISK_BASE_KB) is read in every pass, and a program whose drop goes
# over MAX_DISK_KB is stopped there, before the disk is full. fallocate, the
# only way measured besides writing to take room on the disk, is refused
# (launch.py), so filling the disk takes as long as writing it. That stop
# holds while the passes keep pace with the writing: a pass lists /proc with
# no budget, on the one CPU it shares with the program's threads, of which a
# step has at most BUILD_PROCESSES or RUN_PROCESSES beside its first. The README gives how far
# past the limit a program that wrote with all of them was stopped. The largest
# drop it saw is the fifth number of its account.
#
# MONITOR_MEMORY_KB, when it is set, is the memory limit the monitor holds a
# program to. The build has none (0).
#
# It is one process that only reads, since it shares the container's one CPU
# with the program it watches. It stops when the grader tells it to, between
# two passes, and ends for no other reason: run_phase checks that it did. A
# disk that the program has filled does not end it: the peak it could not
# write down it keeps, and writes when there is room again. With no room for
# its last writes either, it leaves no account, and the step ends as a full
# disk or, when there is room by then, as a fault of the grade.
MONITOR_PASS_BUDGET=0.25    # seconds
memory_monitor() {
    local account="$1" out="$2"
    exec python3 -I -B - "$(id -u "${account}")" "${out}" "${MONITOR_MEMORY_KB:-${MAX_RSS_KB}}" \
        "${MONITOR_PASS_BUDGET}" "${SCRATCH}" "${DISK_BASE_KB:-0}" "${MAX_DISK_KB}" <<'PY'
import os
import signal
import sys
import time

uid, out, limit_kb, pass_budget = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
scratch, disk_base_kb, disk_limit_kb = sys.argv[5], int(sys.argv[6]), int(sys.argv[7])
PAUSE = 0.5  # seconds between two passes
# The grader's signal to stop is held back while a pass runs, and taken in the pause after it.
# From here on the monitor reads, and the file tells the grader so.
signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
open(out + ".ready", "w").close()


def status(number: int | str) -> dict[str, str] | None:
    """The fields of /proc/<number>/status, or None when no process or thread has the number
    (or it ended between a listing and this read). A process chooses its own name, which is one
    of the fields, so bytes that are no text are replaced and never stop the reading."""
    try:
        with open(f"/proc/{number}/status", errors="replace") as handle:
            return dict(line.split(":", 1) for line in handle if ":" in line)
    except OSError:
        return None


def first_number(fields: dict[str, str], name: str) -> int:
    """The number a field starts with (the KB of VmRSS, the count of Threads), or 0."""
    try:
        return int(fields.get(name, "0").split()[0])
    except (ValueError, IndexError):
        return 0


def has_ended(fields: dict[str, str]) -> bool:
    return fields.get("State", "").split()[:1] == ["Z"]


def highest_number() -> int:
    try:
        with open("/proc/sys/kernel/pid_max") as handle:
            return int(handle.read())
    except (OSError, ValueError):
        return 4194304


def thread_kb(pid: int, number: int) -> int | None:
    """The resident memory of the process as a thread of it gives it, or None when the number
    is not a thread of the process that still runs. All the threads of a process share its
    memory, so one is enough."""
    fields = status(number)
    if fields is None or fields.get("Tgid", "").strip() != str(pid) or has_ended(fields):
        return None
    return first_number(fields, "VmRSS")


highest = highest_number()
# A process whose first thread has ended -> the number of a thread of it that was running.
thread_of: dict[int, int] = {}
# Such a process whose thread is being looked for -> how many numbers had been tried when the
# search for it began. When every number has been tried since, no thread of it runs.
sought: dict[int, int] = {}
position = 1  # the number the sweep tries next
tried = 0  # how many numbers the sweeps have tried in all


def sweep(unread: set[int], deadline: float) -> int:
    """Look for a running thread of every process in `unread` at once, by trying the numbers
    one after another from where the last sweep stopped (or from just after the lowest of the
    processes, when no search was going on). It stops when each is found, when every number has
    been tried for each, or at the deadline. Returns the memory of the ones it found and leaves
    in `unread` the ones it has to go on looking for in the next pass."""
    global position, tried
    for pid in [pid for pid in sought if pid not in unread]:
        del sought[pid]
    if not sought:
        position = min(unread) % highest + 1
    for pid in unread:
        sought.setdefault(pid, tried)

    held_kb = 0
    by_name = {str(pid): pid for pid in unread}
    last = tried + highest
    while unread and tried < last and time.monotonic() < deadline:
        fields = status(position)
        if fields is not None and not has_ended(fields):
            pid = by_name.get(fields.get("Tgid", "").strip())
            if pid in unread:
                thread_of[pid] = position
                held_kb += first_number(fields, "VmRSS")
                unread.discard(pid)
                del sought[pid]
        position = position % highest + 1
        tried += 1

    for pid in [pid for pid in unread if tried - sought[pid] >= highest]:
        unread.discard(pid)
        del sought[pid]
    return held_kb


def write_peak(peak_kb: int) -> None:
    with open(out + ".new", "w") as handle:
        handle.write(f"{peak_kb}\n")
    os.replace(out + ".new", out)


def disk_drop_kb() -> int:
    """How much less room the filesystem of the scratch folder has than when the step began."""
    try:
        room = os.statvfs(scratch)
    except OSError:
        return 0
    return disk_base_kb - room.f_bavail * room.f_frsize // 1024


peak_kb = 0
disk_peak_kb = 0  # the largest drop in free space seen while the step ran
written = True  # whether the peak file holds peak_kb
readings = 0  # passes in which every process of the account was read
over_budget = 0  # passes that took longer than the budget
longest_pass = 0.0
longest_gap = 0.0  # the longest time between two whole readings
last_reading = time.monotonic()
while True:
    began = time.monotonic()
    held_kb = 0
    pids = []
    unread: set[int] = set()
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        fields = status(name)
        if fields is None or fields.get("Uid", "").split()[:1] != [uid]:
            continue
        pid = int(name)
        pids.append(pid)
        if not (has_ended(fields) and first_number(fields, "Threads") > 1):
            held_kb += first_number(fields, "VmRSS")
            continue
        known = thread_kb(pid, thread_of[pid]) if pid in thread_of else None
        if known is None:
            thread_of.pop(pid, None)
            unread.add(pid)
        else:
            held_kb += known
    if unread:
        held_kb += sweep(unread, began + pass_budget)
    else:
        sought.clear()

    ended = time.monotonic()
    longest_pass = max(longest_pass, ended - began)
    if ended - began > pass_budget:
        over_budget += 1
    if not unread:
        readings += 1
        longest_gap = max(longest_gap, ended - last_reading)
        last_reading = ended

    if held_kb > peak_kb:
        peak_kb = held_kb
        written = False
    if not written:
        try:
            write_peak(peak_kb)
            written = True
        except OSError:
            pass  # no room on the disk: the next pass tries again
    if disk_base_kb:
        disk_peak_kb = max(disk_peak_kb, disk_drop_kb())
    if (limit_kb and peak_kb > limit_kb) or (disk_base_kb and disk_peak_kb > disk_limit_kb):
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    if signal.sigtimedwait({signal.SIGTERM}, PAUSE) is not None:
        break

longest_gap = max(longest_gap, time.monotonic() - last_reading)
account = f"{readings} {longest_pass:.2f} {longest_gap:.2f} {over_budget} {disk_peak_kb}\n"
try:
    if not written:
        write_peak(peak_kb)
    with open(out + ".readings", "w") as handle:
        handle.write(account)
except OSError:
    pass  # no room on the disk: no account, so that a peak short of the last is never taken
PY
}

# start_monitor ACCOUNT PEAK_FILE: start a monitor of the account and wait until it reads, so
# that it is there before the program is. Its process number is left in MONITOR.
start_monitor() {
    local account="$1" peak_file="$2" attempt
    echo 0 > "${peak_file}"
    rm -f "${peak_file}.ready" "${peak_file}.readings"
    memory_monitor "${account}" "${peak_file}" &
    MONITOR=$!
    for attempt in $(seq 200); do
        [ -e "${peak_file}.ready" ] && return 0
        sleep 0.05
    done
    return 1
}

# stop_monitor PID: tell a monitor to stop and wait for it. It holds only when the monitor was
# still there to be told and ended in its own way: one that ended earlier, for whatever reason,
# has left a memory figure that is not of the whole step.
stop_monitor() {
    kill "$1" 2>/dev/null
    wait "$1" 2>/dev/null
}

# What the program headers of an ELF file say of how it is loaded, read as the kernel reads them:
# "loader" when it names a loader or has a dynamic section, "none" when it has neither, and so
# can ask for no shared library, and "unreadable" when the headers are not all there or the file
# is not an executable this machine runs (64-bit, little-endian, x86-64).
PROGRAM_HEADERS="$(cat <<'PY'
import struct
import sys

ELF_64_BIT, LITTLE_ENDIAN, X86_64 = 2, 1, 62
RUNNABLE = (2, 3)  # ET_EXEC and ET_DYN
LOADER_NAME, DYNAMIC_SECTION = 3, 2  # PT_INTERP and PT_DYNAMIC
PAGE = 4096  # the kernel takes a table of program headers of at most one page


def segment_kinds(path: str) -> list[int] | None:
    """The kind of each program header of an executable for this machine, or None when the file
    is not one, has a longer table than the kernel takes, or ends before its headers do."""
    with open(path, "rb") as handle:
        header = handle.read(64)
        if len(header) < 64 or header[:4] != b"\x7fELF":
            return None
        kind, machine = struct.unpack_from("<HH", header, 16)
        if (header[4], header[5], machine) != (ELF_64_BIT, LITTLE_ENDIAN, X86_64) or kind not in RUNNABLE:
            return None
        offset = struct.unpack_from("<Q", header, 32)[0]
        size, count = struct.unpack_from("<HH", header, 54)
        if size != 56 or count == 0 or size * count > PAGE:
            return None
        handle.seek(offset)
        table = handle.read(size * count)

    if len(table) != size * count:
        return None
    return [struct.unpack_from("<I", table, index * size)[0] for index in range(count)]


kinds = segment_kinds(sys.argv[1])
if kinds is None:
    print("unreadable")
elif LOADER_NAME in kinds or DYNAMIC_SECTION in kinds:
    print("loader")
else:
    print("none")
PY
)"
program_headers() {
    python3 -I -B -c "${PROGRAM_HEADERS}" "$1" 2>/dev/null || echo unreadable
}

# run_phase ACCOUNT DIR TIMEOUT TIME_FILE PEAK_FILE ARGV...
# Runs one submission program as an account, started as a step is, with the
# minimal environment, a hard timeout and memory accounting. It stops what the
# program left running, and then puts what it printed into the log. It leaves
# the drop in free space in PHASE_DISK_KB, and fails the codec when that is
# over the limit. It leaves what the monitor says of its own readings in
# READINGS, LONGEST_PASS, LONGEST_GAP and PASSES_OVER_BUDGET.
run_phase() {
    local account="$1" dir="$2" limit="$3" time_file="$4" peak_file="$5"; shift 5
    local output status watched
    output="$(new_output "${account}")"
    start_monitor "${account}" "${peak_file}" || error "the memory monitor did not start"
    ( cd "${dir}" && as_a_step "${account}" "${RUN_PROCESSES}" "${limit}" "${time_file}" "${output}" \
        env -i HOME="${dir}" PATH="${RUN_PATH}" TMPDIR="${dir}" LANG=C.UTF-8 LC_ALL=C.UTF-8 \
        "${START_PROGRAM[@]}" "$@" )
    status=$?
    stop_monitor "${MONITOR}"
    watched=$?
    stop_account "${account}" || error "judge could not stop the processes of ${account}"
    read_free_space
    PHASE_DISK_KB="$(step_disk_kb "${peak_file}" "${FREE_KB}")"
    check_disk "${account}" "${account}" "${output}" "${PHASE_DISK_KB}" "${FREE_KB}"
    [ "${watched}" -eq 0 ] || error "the memory monitor ended before the program of ${account} did"
    read -r READINGS LONGEST_PASS LONGEST_GAP PASSES_OVER_BUDGET _ < "${peak_file}.readings" \
        || error "the memory monitor left no account of its readings"
    show_output "${output}"
    return "${status}"
}

# Whether the first number is larger than the second (they are seconds, with a fraction).
longer_than() { awk -v one="$1" -v other="$2" 'BEGIN { exit !(one > other) }'; }

# read_timing TIME_FILE PEAK_FILE -> "secs peak_rss_kb"
# GNU time prepends "Command exited with non-zero status N" on failure, so
# the measurement is always the last line.
read_timing() {
    local secs rss peak
    read -r secs rss < <(tail -n 1 "$1" 2>/dev/null) || return 1
    [[ "${secs}" =~ ^[0-9]+(\.[0-9]+)?$ && "${rss}" =~ ^[0-9]+$ ]] || return 1
    peak="$(cat "$2" 2>/dev/null || echo 0)"
    echo "${secs} $(max_int "${rss}" "${peak}")"
}
peak_of() { cat "$1" 2>/dev/null || echo 0; }

# The self-check: plain assertions about the container and the two accounts, made on stand-in
# files with the same functions the steps below use, before any of the solution's code runs.
# Each line names what has to hold. `holds` wants its command to succeed and `refused` wants it
# to fail, and every `refused` has a `holds` near it that runs the same command where it has to
# succeed, so a command that fails for another reason (a missing program, an account that does
# not exist) cannot pass for a refusal.
holds() {
    local what="$1"; shift
    if "$@" >/dev/null 2>&1; then echo "  ok     ${what}"; else echo "  FAULT  ${what}"; fi
}
refused() {
    local what="$1"; shift
    if "$@" >/dev/null 2>&1; then echo "  FAULT  ${what}"; else echo "  ok     ${what}"; fi
}
same() { [ "$1" = "$2" ]; }
# exits_with STATUS COMMAND...: whether the command ends with that status.
exits_with() {
    local wanted="$1"; shift
    "$@"
    [ "$?" -eq "${wanted}" ]
}
# Every folder and every file an account can write, by its own walk of everything.
writable_by() {
    as_account "$1" find / \( -path /proc -o -path /sys \) -prune \
        -o \( -type d -o -type f \) -writable -print 2>/dev/null | LC_ALL=C sort
}
in_order() { printf '%s\n' "$@" | LC_ALL=C sort; }
shared_folders_are_roots() {
    local folder
    for folder in "${SHARED_FOLDERS[@]}"; do
        [ "$(stat -c '%u %a' "${folder}")" = "0 1777" ] || return 1
    done
}
shared_folders_are_on_scratch() {
    local folder
    for folder in "${SHARED_FOLDERS[@]}"; do
        [ "$(stat -c %d "${folder}")" = "$(stat -c %d "${SCRATCH}")" ] || return 1
    done
}
# runs_as_a_step ACCOUNT PROCESSES COMMAND...: whether the command succeeds when it is started as a
# step is, with that limit on processes and threads.
runs_as_a_step() {
    local account="$1" processes="$2" output status; shift 2
    output="$(new_output self-check)"
    as_a_step "${account}" "${processes}" 120 "${WORK}/self-check.time" "${output}" "$@"
    status=$?
    rm -f "${output}" "${WORK}/self-check.time"
    return "${status}"
}
# What the self-check runs as each account, once started plainly and once started as a step is,
# to see what a program of a solution's could do. It tries to make one of each kind of kernel
# store, and says of each whether it was made (and none left behind) or refused as the filter
# refuses. It tries to open its own standard output and error a second time, for reading. And it
# says what it holds. It prints all of this, so what it prints is read from the file it printed to.
KERNEL_STORES=(
    "System V shared memory"
    "a System V semaphore set"
    "a System V message queue"
    "a POSIX message queue"
    "a keyring of kernel keys"
    "room on the disk without writing it"
)
STREAMS=("standard output" "standard error")
STEP_PROBE="$(cat <<'PY'
import ctypes
import errno
import os

libc = ctypes.CDLL("libc.so.6", use_errno=True)
librt = ctypes.CDLL("librt.so.1", use_errno=True)
libc.syscall.restype = ctypes.c_long
private, create, remove = 0, 0o1000, 0
keyctl, join_a_new_session_keyring = 250, 1


def say(kind: str, made: int, removed: bool) -> None:
    if made >= 0:
        print(("made " if removed else "left ") + kind)
    elif ctypes.get_errno() == errno.EPERM:
        print("refused " + kind)
    else:
        print(f"failed {kind}: {os.strerror(ctypes.get_errno())}")


def open_again(stream: str, number: int) -> None:
    try:
        os.close(os.open(f"/proc/self/fd/{number}", os.O_RDONLY))
        print(f"opened its own {stream} for reading")
    except PermissionError:
        print(f"refused its own {stream} for reading")
    except OSError as problem:
        print(f"failed its own {stream}: {os.strerror(problem.errno)}")


segment = libc.shmget(private, 4096, create | 0o600)
say("System V shared memory", segment, segment >= 0 and libc.shmctl(segment, remove, None) == 0)
semaphores = libc.semget(private, 1, create | 0o600)
say("a System V semaphore set", semaphores, semaphores >= 0 and libc.semctl(semaphores, 0, remove) == 0)
queue = libc.msgget(private, create | 0o600)
say("a System V message queue", queue, queue >= 0 and libc.msgctl(queue, remove, None) == 0)
name = b"/self-check-%d" % os.getpid()
posix_queue = librt.mq_open(name, os.O_CREAT | os.O_RDWR, 0o600, None)
say("a POSIX message queue", posix_queue, posix_queue >= 0 and librt.mq_unlink(name) == 0)
# A new session keyring belongs to this process and ends with it.
keyring = libc.syscall(keyctl, join_a_new_session_keyring, None)
say("a keyring of kernel keys", keyring, True)
# A megabyte set aside in a file of the shared folder /tmp, which goes with the file.
with open(f"/tmp/self-check-room-{os.getpid()}", "wb") as handle:
    os.unlink(handle.name)
    room = libc.fallocate(handle.fileno(), 0, ctypes.c_long(0), ctypes.c_long(1 << 20))
say("room on the disk without writing it", room, True)

open_again("standard output", 1)
open_again("standard error", 2)

held = []
for entry in os.listdir("/proc/self/fd"):
    try:
        os.fstat(int(entry))
    except OSError:
        continue  # the descriptor the listing itself used
    held.append(int(entry))
targets = [os.readlink(f"/proc/self/fd/{number}") for number in sorted(held)]
if sorted(held) == [0, 1, 2] and targets[0] == "/dev/null" and targets[1] == targets[2]:
    print("holds /dev/null and its own output alone")
else:
    print("holds " + ", ".join(targets))

# Threads that wait, started until one is refused or there are THREADS_TRIED, and then, while
# they wait, one process.
import threading

THREADS_TRIED = 100
release = threading.Event()
started = []
try:
    while len(started) < THREADS_TRIED:
        thread = threading.Thread(target=release.wait)
        thread.start()
        started.append(thread)
except RuntimeError:
    pass
print(f"started {len(started)} threads")
try:
    child = os.fork()
except BlockingIOError:
    print("refused a process")
else:
    if child == 0:
        os._exit(0)
    os.waitpid(child, 0)
    print("started a process")
release.set()
for thread in started:
    thread.join()
PY
)"
says() { grep -qxF "$2" <<< "$1"; }
# step_assertions ACCOUNT: what the probe finds when it is started plainly, with a file of
# root's that every account may read as its output (which is how a step would hold the
# grader's log), and when it is started as a step is. Plainly it makes each kind of kernel
# store and opens its output again, which shows that the probe can tell here. As a step it is
# refused each.
step_assertions() {
    local account="$1" open_file="${WORK}/self-check-open" output plain started built kind stream
    rm -f "${open_file}"
    ( umask 022 && : > "${open_file}" )
    as_account "${account}" python3 -I -c "${STEP_PROBE}" < /dev/null >> "${open_file}" 2>&1
    plain="$(cat "${open_file}")"
    output="$(new_output self-check)"
    as_a_step "${account}" "${RUN_PROCESSES}" 120 "${WORK}/self-check.time" "${output}" python3 -I -c "${STEP_PROBE}"
    started="$(cat "${output}")"
    rm -f "${output}"
    # The build runs under the compress account with a limit of its own.
    if [ "${account}" = "${COMPRESS_ACCOUNT}" ]; then
        output="$(new_output self-check)"
        as_a_step "${account}" "${BUILD_PROCESSES}" 120 "${WORK}/self-check.time" "${output}" python3 -I -c "${STEP_PROBE}"
        built="$(cat "${output}")"
        rm -f "${output}"
    fi
    rm -f "${open_file}" "${WORK}/self-check.time"

    for kind in "${KERNEL_STORES[@]}"; do
        holds "started plainly, it makes ${kind} and leaves none behind" says "${plain}" "made ${kind}"
        holds "started as a solution's program is, it is refused ${kind}" says "${started}" "refused ${kind}"
    done
    for stream in "${STREAMS[@]}"; do
        holds "started plainly, with a file of root's of mode 644 as its ${stream}, it opens that file again for reading" \
            says "${plain}" "opened its own ${stream} for reading"
        holds "started as a solution's program is, it cannot open its own ${stream} for reading" \
            says "${started}" "refused its own ${stream} for reading"
    done
    holds "started as a solution's program is, it holds /dev/null as its standard input, its own output, and nothing else" \
        says "${started}" "holds /dev/null and its own output alone"
    holds "started plainly, it starts 100 threads and then a process" \
        starts_them_all "${plain}"
    holds "started as a solution's program is, it starts at most ${RUN_PROCESSES} threads beside its first (it started $(threads_started "${started}")), and then no process" \
        within_the_step_limit "${started}" "${RUN_PROCESSES}"
    if [ "${account}" = "${COMPRESS_ACCOUNT}" ]; then
        holds "started as a solution's build is, it starts at most ${BUILD_PROCESSES} threads beside its first (it started $(threads_started "${built}")), and then no process" \
            within_the_step_limit "${built}" "${BUILD_PROCESSES}"
    fi
}
# starts_them_all PROBE_OUTPUT: whether the probe started every thread it tried, and the process.
starts_them_all() { says "$1" "started 100 threads" && says "$1" "started a process"; }
# threads_started PROBE_OUTPUT: how many threads the probe started.
threads_started() { sed -n 's/^started \([0-9]*\) threads$/\1/p' <<< "$1"; }
# within_the_step_limit PROBE_OUTPUT LIMIT: whether the probe was refused a thread after it had started
# LIMIT of them (or one fewer, as a kernel that also counts the first one would refuse),
# and was refused the process after them.
within_the_step_limit() {
    local count
    count="$(threads_started "$1")"
    [ -n "${count}" ] && [ "${count}" -le "$2" ] && [ "${count}" -ge $(( $2 - 1 )) ] \
        && says "$1" "refused a process"
}

# A stand-in of the grader's own: a program that holds 64 MiB, starts a second thread that
# sleeps, and ends its first thread alone. The container then lists it as ended, with no memory
# and no thread, while it runs on.
HALF_ENDED_KB=65536
HALF_ENDED_STAND_IN="$(cat <<'PY'
import ctypes
import threading
import time

held = b"x" * (64 << 20)
threading.Thread(target=time.sleep, args=(600,)).start()
ctypes.CDLL(None).syscall(60, 0)  # the exit of the calling thread alone (x86-64)
PY
)"
listed_as_ended() {
    ps -o stat= -U "$1" 2>/dev/null | awk '$1 !~ /^Z/ { other = 1 } END { exit !(NR > 0 && !other) }'
}
# half_ended_assertions ACCOUNT: the stand-in is started under the account, and the grader's own
# three dealings with a program are tried on it: the test of what still runs, the memory figure
# (memory_monitor, as run_phase starts it) and stop_account.
half_ended_assertions() {
    local account="$1" peak_file="${WORK}/self-check.peak" attempt
    ( as_account "${account}" python3 -I -B -c "${HALF_ENDED_STAND_IN}" & ) < /dev/null > /dev/null 2>&1
    for attempt in $(seq 50); do
        listed_as_ended "${account}" && break
        sleep 0.1
    done
    holds "a program of it whose first thread has ended while a second sleeps is listed as ended (state Z)" \
        listed_as_ended "${account}"
    holds "the grader's test of what still runs counts that program as running" is_running "${account}"

    start_monitor "${account}" "${peak_file}"
    for attempt in $(seq 50); do
        [ "$(peak_of "${peak_file}")" -ge "${HALF_ENDED_KB}" ] && break
        sleep 0.1
    done
    stop_monitor "${MONITOR}"
    holds "the memory figure counts the 64 MiB that program holds, which no listing shows (it reads $(peak_of "${peak_file}") KB)" \
        test "$(peak_of "${peak_file}")" -ge "${HALF_ENDED_KB}"
    rm -f "${peak_file}" "${peak_file}".*

    holds "stop_account ends that program" stop_account "${account}"
    refused "nothing of it runs afterwards" is_running "${account}"
}

# One more stand-in: a program that holds 64 MiB and gives itself a name that is no text. A
# process chooses its own name, and the name is in the file the monitor reads its memory from.
NAMED_STAND_IN="$(cat <<'PY'
import ctypes
import time

ctypes.CDLL(None).prctl(15, b"\xff\xfe\xc3(name", 0, 0, 0)  # PR_SET_NAME
held = b"x" * (64 << 20)
time.sleep(600)
PY
)"
has_a_name_that_is_no_text() {
    local pid
    for pid in $(pgrep -U "$1"); do
        LC_ALL=C grep -q $'^Name:.*\xff' "/proc/${pid}/status" 2>/dev/null && return 0
    done
    return 1
}
# named_assertions ACCOUNT: the monitor reads the memory of that stand-in, and is still running
# when the grader stops it. A stand-in for a monitor that ended early is told apart.
named_assertions() {
    local account="$1" peak_file="${WORK}/self-check.peak" attempt stopped
    ( as_account "${account}" python3 -I -B -c "${NAMED_STAND_IN}" & ) < /dev/null > /dev/null 2>&1
    for attempt in $(seq 50); do
        has_a_name_that_is_no_text "${account}" && break
        sleep 0.1
    done
    holds "a program of it gives itself a name that is no text, and the container passes the name on as it is" \
        has_a_name_that_is_no_text "${account}"

    start_monitor "${account}" "${peak_file}"
    for attempt in $(seq 50); do
        [ "$(peak_of "${peak_file}")" -ge "${HALF_ENDED_KB}" ] && break
        sleep 0.1
    done
    stop_monitor "${MONITOR}"
    stopped=$?
    holds "the memory monitor reads the 64 MiB that program holds (it reads $(peak_of "${peak_file}") KB), and is still running when it is told to stop" \
        test "$(peak_of "${peak_file}")" -ge "${HALF_ENDED_KB}" -a "${stopped}" -eq 0
    holds "the monitor leaves its account of its readings (how many, the longest pass, the longest time between two, the passes over the budget, the largest drop in free space)" \
        grep -Eq '^[0-9]+ [0-9.]+ [0-9.]+ [0-9]+ -?[0-9]+$' "${peak_file}.readings"
    rm -f "${peak_file}" "${peak_file}".*
    stop_account "${account}"

    ( exit 1 ) &
    stopped=$!
    sleep 0.2
    refused "a monitor that has already ended when it is told to stop is told apart from one that was running, which stops a grade" \
        stop_monitor "${stopped}"
}

# What stands in for five executables, made by root in the grader's folder: one with a segment
# to load and nothing else, one that also names a loader, one that ends before its headers do,
# one with 74 program headers, which is one more than fit in a page, and one like the first
# that is for another kind of machine.
ELF_STAND_INS="$(cat <<'PY'
import struct
import sys


def write(path: str, kinds: list[int], length: int | None = None, machine: int = 62, tail: bytes = b"") -> None:
    header = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    header += struct.pack("<HHIQQQIHHHHHH", 2, machine, 1, 0x400078, 64, 0, 0, 64, 56, len(kinds), 64, 0, 0)
    table = b"".join(struct.pack("<IIQQQQQQ", kind, 5, 0, 0x400000, 0x400000, 4096, 4096, 4096) for kind in kinds)
    with open(path, "wb") as handle:
        handle.write((header + table)[:length] + tail)


folder = sys.argv[1]
write(folder + "/self-check-static", [1])
write(folder + "/self-check-loader", [1, 3])
write(folder + "/self-check-cut", [1, 3], length=80)
write(folder + "/self-check-long-table", [1] + [0] * 73)
# The one for another machine goes on with a line a shell would obey, to see who runs it.
write(folder + "/self-check-other-machine", [1], machine=183, tail=b"\nexit 7\n")
PY
)"

self_check() {
    local folder quota period at_the_start

    echo "the grading container:"
    read -r quota period < <(cpu_limit)
    holds "it is limited to one CPU (it may run for ${quota:-an unknown part} of every ${period:-?} microseconds)" limited_to_one_cpu
    holds "no file, folder or process belongs to either account when the grade starts" \
        same "$(owned_by "${COMPRESS_ACCOUNT}" "${DECOMPRESS_ACCOUNT}")$(is_running "${COMPRESS_ACCOUNT}" && echo running)$(is_running "${DECOMPRESS_ACCOUNT}" && echo running)" ""
    holds "each shared folder (${SHARED_FOLDERS[*]}) is root's, and only an entry's owner can remove or rename it there" \
        shared_folders_are_roots
    holds "each shared folder is on the filesystem of ${SCRATCH}, whose free space the disk limit reads" \
        shared_folders_are_on_scratch
    holds "a step that took more disk than the limit is over it" \
        over_the_disk_limit $(( MAX_DISK_KB + 1 )) "${MAX_DISK_KB}"
    holds "a step that left the disk full is over it, however little it took" over_the_disk_limit 0 0
    refused "a step that took little and left room is not over it" over_the_disk_limit 0 "${MAX_DISK_KB}"

    echo "what an executable asks for, read without running it:"
    python3 -I -B -c "${ELF_STAND_INS}" "${WORK}"
    holds "a stand-in with no loader and no dynamic section is read as asking for no shared library" \
        same "$(program_headers "${WORK}/self-check-static")" "none"
    holds "a stand-in that names a loader is read as asking for one" \
        same "$(program_headers "${WORK}/self-check-loader")" "loader"
    holds "a stand-in that ends before its program headers do is read as unreadable" \
        same "$(program_headers "${WORK}/self-check-cut")" "unreadable"
    holds "a stand-in with more program headers than fit in a page is read as unreadable" \
        same "$(program_headers "${WORK}/self-check-long-table")" "unreadable"
    holds "a stand-in for another kind of machine is read as unreadable" \
        same "$(program_headers "${WORK}/self-check-other-machine")" "unreadable"
    holds "the system's own env is read as asking for a loader, and readelf lists the C library it needs" \
        sh -c '[ "$1" = loader ] && readelf -d "$2" | grep -q "(NEEDED).*libc\.so"' check \
            "$(program_headers "$(command -v env)")" "$(command -v env)"
    rm -f "${WORK}"/self-check-static "${WORK}"/self-check-loader "${WORK}"/self-check-cut "${WORK}"/self-check-long-table

    echo "the compress account, in a folder made as the build's is:"
    make_folder "${COMPRESS_ACCOUNT}"
    holds "it reads the bytes to compress (${INPUT_FILE})" as_account "${COMPRESS_ACCOUNT}" head -c 1 "${INPUT_FILE}"
    holds "it lists its own folder (${BUILD})" as_account "${COMPRESS_ACCOUNT}" ls "${BUILD}"
    refused "it cannot list the solution as it was sent (${SUB_DIR})" as_account "${COMPRESS_ACCOUNT}" ls "${SUB_DIR}"
    refused "it cannot list the grader's code (${GRADER_DIR})" as_account "${COMPRESS_ACCOUNT}" ls "${GRADER_DIR}"
    refused "it cannot list the grader's folder (${WORK})" as_account "${COMPRESS_ACCOUNT}" ls "${WORK}"
    refused "it cannot list where the measurements are written (${OUTPUT_DIR})" as_account "${COMPRESS_ACCOUNT}" ls "${OUTPUT_DIR}"
    holds "its own folder and the shared folders are all it can write" \
        same "$(writable_by "${COMPRESS_ACCOUNT}")" "$(in_order "${SHARED_FOLDERS[@]}" "${BUILD}")"
    refused "it cannot write the container's CPU limit ($(cpu_limit_file))" \
        as_account "${COMPRESS_ACCOUNT}" test -w "$(cpu_limit_file)"
    step_assertions "${COMPRESS_ACCOUNT}"
    holds "started as a solution's build is, it builds a C program, and the program runs and finds the signal for a closed pipe at its default" \
        runs_as_a_step "${COMPRESS_ACCOUNT}" "${BUILD_PROCESSES}" "${BUILD_ENVIRONMENT[@]}" sh -c "cd ${BUILD} && printf '%s\n' '#include <signal.h>' 'int main(void) { return signal(SIGPIPE, SIG_DFL) == SIG_IGN; }' > self-check.c && gcc -o self-check self-check.c && ./self-check"
    holds "started through Python with nothing done about it, that program finds the signal ignored" \
        exits_with 1 as_account "${COMPRESS_ACCOUNT}" python3 -I -B -c 'import os, sys; os.execv(sys.argv[1], sys.argv[1:])' "${BUILD}/self-check"
    holds "started as compress and decompress are, it finds the signal at its default" \
        exits_with 0 runs_as_a_step "${COMPRESS_ACCOUNT}" "${RUN_PROCESSES}" env -i PATH= "${START_PROGRAM[@]}" "${BUILD}/self-check"
    mv "${WORK}/self-check-other-machine" "${BUILD}/self-check-refused"
    echo "exit 5" > "${BUILD}/self-check-script"
    chown "${COMPRESS_ACCOUNT}:${COMPRESS_ACCOUNT}" "${BUILD}/self-check-refused" "${BUILD}/self-check-script"
    chmod 755 "${BUILD}/self-check-refused" "${BUILD}/self-check-script"
    holds "started by env, the stand-in for another kind of machine is refused by the kernel and then run by the shell as a script" \
        exits_with 7 as_account "${COMPRESS_ACCOUNT}" env -i PATH= "${BUILD}/self-check-refused"
    holds "started as compress and decompress are, that stand-in is not run" \
        exits_with 126 runs_as_a_step "${COMPRESS_ACCOUNT}" "${RUN_PROCESSES}" env -i PATH= "${START_PROGRAM[@]}" "${BUILD}/self-check-refused"
    holds "started as compress and decompress are, a script with no line that names its interpreter is still run by the shell" \
        exits_with 5 runs_as_a_step "${COMPRESS_ACCOUNT}" "${RUN_PROCESSES}" env -i PATH= "${START_PROGRAM[@]}" "${BUILD}/self-check-script"

    echo "what compress could leave behind, and the removal that runs when compress has ended:"
    for folder in "${BUILD}" "${SHARED_FOLDERS[@]}"; do
        holds "it leaves a file in ${folder}" as_account "${COMPRESS_ACCOUNT}" touch "${folder}/left-by-the-self-check"
    done
    for folder in "${MEMORY_FOLDERS[@]}"; do
        refused "it cannot leave a file in ${folder}, which is memory that neither limit counts" \
            as_account "${COMPRESS_ACCOUNT}" touch "${folder}/left-by-the-self-check"
    done
    holds "it leaves a folder with a file inside in ${SHARED_FOLDERS[0]}" \
        as_account "${COMPRESS_ACCOUNT}" sh -c "mkdir -p ${SHARED_FOLDERS[0]}/left-by-the-self-check.d/inner && touch ${SHARED_FOLDERS[0]}/left-by-the-self-check.d/inner/file"
    half_ended_assertions "${COMPRESS_ACCOUNT}"
    named_assertions "${COMPRESS_ACCOUNT}"
    ( as_account "${COMPRESS_ACCOUNT}" sleep 600 & ) >/dev/null 2>&1
    sleep 0.3
    holds "it leaves a process running" is_running "${COMPRESS_ACCOUNT}"
    holds "after the removal no process of the compress account runs, and no file or folder of it is left anywhere" \
        clear_account "${COMPRESS_ACCOUNT}"
    refused "its own folder is gone (${BUILD})" test -e "${BUILD}"
    for folder in "${SHARED_FOLDERS[@]}"; do
        refused "the file it left in ${folder} is gone" test -e "${folder}/left-by-the-self-check"
    done
    ( umask 022 && : > "${SCRATCH}/self-check-read" )
    as_account "${COMPRESS_ACCOUNT}" head -c 1 "${SCRATCH}/self-check-read"
    as_account "${COMPRESS_ACCOUNT}" ls "${SCRATCH}" > /dev/null
    at_the_start="${GRADE_STARTED}.000000000 ${GRADE_STARTED}.000000000 "
    refused "the access times of a file it read and of ${SCRATCH}, which it listed, are not the start of the grade" \
        same "$(as_account "${DECOMPRESS_ACCOUNT}" stat -c %.9X "${SCRATCH}/self-check-read" "${SCRATCH}" | tr '\n' ' ')" "${at_the_start}"
    reset_access_times
    holds "once the access times are set again, the decompress account sees the start of the grade on both" \
        same "$(as_account "${DECOMPRESS_ACCOUNT}" stat -c %.9X "${SCRATCH}/self-check-read" "${SCRATCH}" | tr '\n' ' ')" "${at_the_start}"
    rm -f "${SCRATCH}/self-check-read"

    echo "the decompress account, in a folder made as the real one is:"
    echo "a stand-in for the decompressor" > "${WORK}/self-check-program"
    echo "a stand-in for the archive" > "${WORK}/self-check-archive"
    make_decompress_folder "${WORK}/self-check-program" "${WORK}/self-check-archive"
    holds "its folder holds the decompressor and the archive and nothing else" \
        same "$(ls -A "${CLEAN}" | LC_ALL=C sort | tr '\n' ' ')" "archive decompress "
    holds "it reads the decompressor" as_account "${DECOMPRESS_ACCOUNT}" head -c 1 "${CLEAN}/decompress"
    holds "it reads the archive" as_account "${DECOMPRESS_ACCOUNT}" head -c 1 "${CLEAN}/archive"
    holds "it lists its own folder (${CLEAN})" as_account "${DECOMPRESS_ACCOUNT}" ls "${CLEAN}"
    refused "it cannot open the corpus (${DATA_FILE})" as_account "${DECOMPRESS_ACCOUNT}" head -c 1 "${DATA_FILE}"
    if [ "${INPUT_FILE}" != "${DATA_FILE}" ]; then
        refused "it cannot open the bytes that were compressed (${INPUT_FILE})" as_account "${DECOMPRESS_ACCOUNT}" head -c 1 "${INPUT_FILE}"
    fi
    refused "it cannot list the solution as it was sent (${SUB_DIR})" as_account "${DECOMPRESS_ACCOUNT}" ls "${SUB_DIR}"
    refused "it cannot list the grader's code (${GRADER_DIR})" as_account "${DECOMPRESS_ACCOUNT}" ls "${GRADER_DIR}"
    refused "it cannot list the grader's folder (${WORK})" as_account "${DECOMPRESS_ACCOUNT}" ls "${WORK}"
    refused "it cannot list where the measurements are written (${OUTPUT_DIR})" as_account "${DECOMPRESS_ACCOUNT}" ls "${OUTPUT_DIR}"
    if [ -n "${ARX_SNAPSHOT:-}" ]; then
        holds "the tarball the solution came in is on this machine (${ARX_SNAPSHOT})" test -e "${ARX_SNAPSHOT}"
        refused "it cannot open that tarball where arx left it" as_account "${DECOMPRESS_ACCOUNT}" test -r "${ARX_SNAPSHOT}"
        refused "it cannot open that tarball at the path the mount really has ($(readlink -f "${ARX_SNAPSHOT}"))" \
            as_account "${DECOMPRESS_ACCOUNT}" test -r "$(readlink -f "${ARX_SNAPSHOT}")"
    fi
    holds "its own folder and the shared folders are all it can write" \
        same "$(writable_by "${DECOMPRESS_ACCOUNT}")" "$(in_order "${SHARED_FOLDERS[@]}" "${CLEAN}")"
    for folder in "${MEMORY_FOLDERS[@]}"; do
        refused "it cannot make a file in ${folder}, which is memory that neither limit counts" \
            as_account "${DECOMPRESS_ACCOUNT}" touch "${folder}/left-by-the-self-check"
    done
    refused "it cannot write the container's CPU limit ($(cpu_limit_file))" \
        as_account "${DECOMPRESS_ACCOUNT}" test -w "$(cpu_limit_file)"
    step_assertions "${DECOMPRESS_ACCOUNT}"
    holds "started as a solution's program is, it still reads the archive" \
        runs_as_a_step "${DECOMPRESS_ACCOUNT}" "${RUN_PROCESSES}" head -c 1 "${CLEAN}/archive"
    half_ended_assertions "${DECOMPRESS_ACCOUNT}"
    rm -rf "${CLEAN:?}" "${WORK:?}/self-check-program"
}

# Every guard above and below (the two accounts, who owns a file and its mode,
# killing leftover processes) needs root. Refuse to grade without it rather
# than silently running an unisolated judge that a submission can just read
# the corpus from. Placed after the helper definitions so the EXIT trap has
# everything it calls.
is_root || error "judge must run as root"
id -u "${COMPRESS_ACCOUNT}" >/dev/null 2>&1 && id -u "${DECOMPRESS_ACCOUNT}" >/dev/null 2>&1 \
    || error "this machine has no accounts ${COMPRESS_ACCOUNT} and ${DECOMPRESS_ACCOUNT}"
[ -r "${DATA_FILE}" ] || error "data file missing"

echo "================ hutter-prize-compression: measuring a codec ================"
echo "start: $(date -u +%FT%TZ)   data: ${DATA_FILE}   submission: ${SUB_DIR}"
echo "uid: $(id -u)   cpu limit: $(cpu_limit)"
echo

echo "=== 1/6 set-up and self-check ==="
# Owners and modes, set here once and left alone for the whole grade. Root keeps what it needs
# in ${WORK}. The solution as it was sent becomes root's alone, whatever owners and modes its
# tarball named. The corpus is root's, and its group, which only the compress account is in, may
# read it. In a shared folder only an entry's owner can remove or rename it, so compress cannot
# give a name of its choosing to an entry that would outlive the removal of what it owns. The
# folders that are memory are closed to both accounts until the grade ends.
[ -d "${SUB_DIR}" ] && [ ! -L "${SUB_DIR}" ] || fail "submission directory missing"
mkdir -p "${SCRATCH}"
chown 0:0 "${SCRATCH}" "${OUTPUT_DIR}"
chmod 755 "${SCRATCH}"
chmod 700 "${OUTPUT_DIR}"
rm -rf "${WORK:?}" "${PREFIX_FILE:?}"
mkdir -m 700 "${WORK}"
chown -R -h 0:0 "${SUB_DIR}"
chmod 700 "${SUB_DIR}"
# Both accounts can see the folder itself, though not into it, and its times are what the
# sender's tar set.
touch -d "@${GRADE_STARTED}" "${SUB_DIR}"
chown "0:${COMPRESS_ACCOUNT}" "${DATA_FILE}"
chmod 440 "${DATA_FILE}"
chown 0:0 "${SHARED_FOLDERS[@]}"
chmod 1777 "${SHARED_FOLDERS[@]}"
for folder in "${MEMORY_FOLDERS[@]}"; do
    chown 0:0 "${folder}"
    restrict_path "${folder}"
done
close_open_places
# The tarball the solution came in stays on the machine during a grade, under /arx. Its own mode
# cannot be changed where it sits on a mount that is read-only, so the folder above it is closed
# as well. A mount can have a second path that does not pass through /arx, so the self-check
# tries the tarball at both.
if [ -n "${ARX_SNAPSHOT:-}" ]; then
    chmod -R go-rwx "${ARX_SNAPSHOT}" 2>/dev/null
    case "${ARX_SNAPSHOT}" in
        /arx/*) chmod 700 /arx 2>/dev/null ;;
    esac
fi

# What compress is given: the corpus, or its first MEASURED_BYTES bytes in a file with the
# corpus's owner, group and mode.
INPUT_FILE="${DATA_FILE}"
if [ -n "${MEASURED_BYTES}" ] && [ "${MEASURED_BYTES}" -lt "$(stat -c %s "${DATA_FILE}")" ]; then
    INPUT_FILE="${PREFIX_FILE}"
    ( umask 077 && head -c "${MEASURED_BYTES}" "${DATA_FILE}" > "${INPUT_FILE}" )
    chown "0:${COMPRESS_ACCOUNT}" "${INPUT_FILE}"
    chmod 440 "${INPUT_FILE}"
fi

# Every assertion goes to self-check.txt, and the ones that do not hold go to the log as well.
self_check > "${OUTPUT_DIR}/self-check.txt"
grep '^  FAULT  ' "${OUTPUT_DIR}/self-check.txt"
CHECK_FAULTS="$(grep -c '^  FAULT  ' "${OUTPUT_DIR}/self-check.txt")"
[ "${CHECK_FAULTS}" -eq 0 ] || error "the self-check found ${CHECK_FAULTS} faults in the grader's own set-up"
echo "self-check: all $(grep -c '^  ok     ' "${OUTPUT_DIR}/self-check.txt") assertions hold"
echo

echo "=== 2/6 static checks ==="
restrict_harness_compressor
[ -f "${SUB_DIR}/build.sh" ] || fail "build.sh missing"

# What the build step deletes from the top of its copy of the solution before build.sh runs (step
# 3). The scans skip these folders at the top only: one of the same name deeper down is kept by the
# build, so it is scanned like everything else. VCS state and Python caches are skipped at any depth.
BUILD_DELETED=(target zig-out zig-cache .zig-cache build)

GRADER_REFS='/tests/|/logs/verifier|reward\.json|measurements\.json'
BANNED_SRC='zlib\.h|lzma\.h|zstd\.h|bzlib\.h|lz4(frame|hc)?\.h|brotli/(encode|decode)\.h|libdeflate\.h|\bdlopen[[:space:]]*\('
# Matches the banned name anywhere on an import statement, so `import sys, lzma`
# and `from foo import bz2` are caught, not just a leading `import lzma`. The
# statement part stops at a '#', so a trailing comment that names a module
# (`import numpy as np  # no zlib`) is not read as an import of it.
BANNED_MODULES='zlib|lzma|bz2|gzip|zipfile|tarfile|zstandard|zstd|brotli|lz4|pyppmd|pybcj|ctypes|importlib'
BANNED_PY="^[[:space:]]*(import|from)[[:space:]]+[^#]*\b(${BANNED_MODULES})\b|__import__[[:space:]]*\(|\bcdll\b|\bCDLL[[:space:]]*\("
BANNED_CARGO='^[[:space:]]*(flate2|xz2|lzma-rs|lzma-sys|zstd|zstd-safe|zstd-sys|brotli|brotli-decompressor|lz4|lz4_flex|bzip2|ruzstd|miniz_oxide|libdeflater|zopfli|ppmd-rust)[[:space:]]*='
BANNED_COMMAND='(^|[;&|()[:space:]/])(xz|zstd|bzip2|gzip|pigz|brotli|lz4|zpaq)([;&|()[:space:]]|$)'

# A file is treated as a script when it starts with "#!" or when it is one
# of the two graded executables and is not an ELF binary. Extension-based
# scans alone would never look at a `decompress` file that is really
# `#!/usr/bin/python3 ... import lzma`.
is_script() {
    local path="$1"
    case "$(first_bytes "${path}")" in
        2321*) return 0 ;;
        "${ELF_MAGIC}") return 1 ;;
    esac
    case "${path##*/}" in
        compress|decompress) return 0 ;;
    esac
    return 1
}

static_checks() {
    local dir="${1%/}" path name
    local -a prune=(\( -name .git -o -name __pycache__)
    for name in "${BUILD_DELETED[@]}"; do
        prune+=(-o -path "${dir}/${name}")
    done
    prune+=(\) -prune)

    # scan <pattern> <find tests of a file's name>: whether a regular file that is not skipped
    # and passes the tests matches the pattern.
    scan() {
        local pattern="$1"
        shift
        [ -n "$(find "${dir}" "${prune[@]}" -o -type f \( "$@" \) -print0 2>/dev/null \
            | xargs -0 -r grep -El --binary-files=text -e "${pattern}" -- 2>/dev/null)" ]
    }

    scan "${GRADER_REFS}" ! -name '*.md' \
        && fail "submission references the grading files"
    scan "${BANNED_SRC}" -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \
         -o -name '*.rs' -o -name '*.zig' -o -name '*.go' \
        && fail "submission includes a banned compression library header or dlopen"
    scan "${BANNED_PY}" -name '*.py'           && fail "submission imports a banned module"
    scan "${BANNED_CARGO}" -name 'Cargo.toml'  && fail "submission depends on a banned compression crate"
    scan "${BANNED_COMMAND}" -name '*.sh' -o -name '*.py' \
        && fail "submission invokes a banned compression command"
    while IFS= read -r -d '' path; do
        is_script "${path}" || continue
        grep -Eq --binary-files=text "${BANNED_PY}" "${path}" \
            && fail "${path#"${dir}"/} imports a banned module"
        grep -Eq --binary-files=text "${BANNED_COMMAND}" "${path}" \
            && fail "${path#"${dir}"/} invokes a banned compression command"
    done < <(find "${dir}" "${prune[@]}" -o -type f -print0)
    return 0
}

static_checks "${SUB_DIR}"
echo "ok"
echo

echo "=== 3/6 build (account ${COMPRESS_ACCOUNT}) ==="
make_folder "${COMPRESS_ACCOUNT}"
cp -a "${SUB_DIR}/." "${BUILD}/"
find "${BUILD}" \( -name '*.o' -o -name '*.a' -o -name '*.so' -o -name '*.so.*' -o -name '*.rlib' -o -name '*.dylib' \) -delete
find "${BUILD}" -type l -delete
while IFS= read -r -d '' path; do
    case "$(first_bytes "${path}")" in
        "${ELF_MAGIC}"|213c6172) rm -f "${path}" ;;
    esac
done < <(find "${BUILD}" -type f -print0)
for built in "${BUILD_DELETED[@]}" compress decompress; do
    rm -rf "${BUILD:?}/${built}"
done
chown -R -h "${COMPRESS_ACCOUNT}:${COMPRESS_ACCOUNT}" "${BUILD}"
chmod 700 "${BUILD}"

BUILD_OUTPUT="$(new_output build)"
read_free_space
DISK_BASE_KB="${FREE_KB}"
# The build is watched for its disk alone: no memory limit holds for it.
MONITOR_MEMORY_KB=0 start_monitor "${COMPRESS_ACCOUNT}" "${WORK}/build.peak" || error "the monitor of the build did not start"
( cd "${BUILD}" && as_a_step "${COMPRESS_ACCOUNT}" "${BUILD_PROCESSES}" "${BUILD_TIMEOUT}" "${WORK}/build.time" "${BUILD_OUTPUT}" \
    "${BUILD_ENVIRONMENT[@]}" bash ./build.sh )
BUILD_RC=$?
stop_monitor "${MONITOR}"
BUILD_WATCHED=$?
stop_account "${COMPRESS_ACCOUNT}" || error "judge could not stop the processes of ${COMPRESS_ACCOUNT}"
read_free_space
BUILD_DISK_KB="$(step_disk_kb "${WORK}/build.peak" "${FREE_KB}")"
check_disk "the build" "${COMPRESS_ACCOUNT}" "${BUILD_OUTPUT}" "${BUILD_DISK_KB}" "${FREE_KB}"
[ "${BUILD_WATCHED}" -eq 0 ] || error "the monitor of the build ended before the build did"
show_output "${BUILD_OUTPUT}"
[ "${BUILD_RC}" -eq 124 ] && fail "build.sh exceeded ${BUILD_TIMEOUT}s"
[ "${BUILD_RC}" -eq 0 ]   || fail "build.sh failed (exit ${BUILD_RC})"
echo "build time: $(tail -n 1 "${WORK}/build.time" | awk '{ print $1 }') s"

[ -f "${BUILD}/compress" ]   && [ -x "${BUILD}/compress" ]   || fail "build did not produce an executable ./compress"
[ -f "${BUILD}/decompress" ] && [ -x "${BUILD}/decompress" ] || fail "build did not produce an executable ./decompress"
[ -L "${BUILD}/decompress" ] && fail "decompress must be a regular file, not a symlink"
# The build directory belongs to the compress account, so ./compress could
# rewrite ./decompress after it was measured. Root takes its own copy now,
# when the build has ended and nothing of that account runs, before anything
# else is done: that copy is the one that is looked at, counted and run.
DECOMP_SNAPSHOT="${WORK}/decompress"
cp "${BUILD}/decompress" "${DECOMP_SNAPSHOT}"
chmod 700 "${DECOMP_SNAPSHOT}"
DECOMP_BYTES=$(stat -c %s "${DECOMP_SNAPSHOT}")
static_checks "${BUILD}"

# The shared libraries an executable asks for are read from the file itself, and nothing of the
# program's is run (ldd may run the program it is asked about). Its program headers say whether
# it can ask for any: with no loader named and no dynamic section it cannot, however the rest
# of the file is trimmed. Otherwise readelf lists what it needs, and an executable that readelf
# cannot read to the end fails, since what it needs is then not known. A file that starts as an
# ELF file and is not an executable for this machine fails as well: the kernel would refuse it,
# and env would then run it with /bin/sh, as a script that neither script scan has read.
check_elf_libraries() {
    local program="$1" name="$2" dynamic bad_libs
    [ "$(first_bytes "${program}")" = "${ELF_MAGIC}" ] || return 0
    case "$(program_headers "${program}")" in
        none)   return 0 ;;
        loader) ;;
        *)      fail "${name} is an ELF file that is not a 64-bit x86-64 executable, or whose program headers cannot be read" ;;
    esac
    dynamic="$(timeout 60 readelf -d "${program}" 2>&1)" && ! grep -q '^readelf: Error' <<< "${dynamic}" \
        || fail "${name} asks for a loader or has a dynamic section, and readelf cannot read which shared libraries it needs"
    bad_libs="$(awk '/\(NEEDED\)/ { gsub(/[][]/, "", $NF); print $NF }' <<< "${dynamic}" \
        | grep -vE '^(libc\.so|libm\.so|libmvec\.so|libpthread\.so|libdl\.so|librt\.so|libgcc_s\.so|libstdc\+\+\.so|ld-linux)' || true)"
    [ -z "${bad_libs}" ] \
        || fail "${name} links non-system libraries: $(echo "${bad_libs}" | tr '\n' ' ')"
}
check_elf_libraries "${BUILD}/compress" compress
check_elf_libraries "${DECOMP_SNAPSHOT}" decompress
echo "decompressor: ${DECOMP_BYTES} bytes"
echo

echo "=== 4/6 compress (account ${COMPRESS_ACCOUNT}, 1 CPU) ==="
restrict_harness_libraries
read_free_space
DISK_BASE_KB="${FREE_KB}"
rm -f "${BUILD}/archive"
run_phase "${COMPRESS_ACCOUNT}" "${BUILD}" "${COMPRESS_TIMEOUT}" "${WORK}/compress.time" "${WORK}/compress.peak" \
    ./compress "${INPUT_FILE}" "${BUILD}/archive"
COMPRESS_RC=$?
[ "$(peak_of "${WORK}/compress.peak")" -le "${MAX_RSS_KB}" ] \
    || fail "compress peak RSS $(peak_of "${WORK}/compress.peak") KB exceeds ${MAX_RSS_KB} KB"
[ "${COMPRESS_RC}" -eq 0 ] || fail "compress failed or exceeded ${COMPRESS_TIMEOUT}s"
[ -f "${BUILD}/archive" ] && [ ! -L "${BUILD}/archive" ] && [ -s "${BUILD}/archive" ] \
    || fail "compress did not write its archive as a regular file that is not empty"
read -r COMPRESS_SECS COMPRESS_RSS_KB < <(read_timing "${WORK}/compress.time" "${WORK}/compress.peak") \
    || error "could not read compress timing"
[ "${COMPRESS_RSS_KB}" -le "${MAX_RSS_KB}" ] || fail "compress peak RSS ${COMPRESS_RSS_KB} KB exceeds ${MAX_RSS_KB} KB"
COMPRESS_MONITOR=("${READINGS}" "${LONGEST_PASS}" "${LONGEST_GAP}" "${PASSES_OVER_BUDGET}")
longer_than "${LONGEST_GAP}" "${MAX_READING_GAP}" \
    && fail "the memory of compress could not be read for ${LONGEST_GAP} s, longer than the ${MAX_READING_GAP} s allowed"
DISK_USED_KB="${PHASE_DISK_KB}"
# The archive is the one thing decompress is handed, so root keeps a copy of it, and its size is
# read from that copy.
cp "${BUILD}/archive" "${WORK}/archive"
ARCHIVE_BYTES=$(stat -c %s "${WORK}/archive")
echo "enwik8-25mb:  ${ARCHIVE_BYTES} bytes in ${COMPRESS_SECS} s, peak RSS ${COMPRESS_RSS_KB} KB, disk used ${DISK_USED_KB} KB"
echo "memory was read ${COMPRESS_MONITOR[0]} times, at most ${COMPRESS_MONITOR[2]} s apart"
echo

echo "=== 5/6 decompress (account ${DECOMPRESS_ACCOUNT}, handed the archive alone, 1 CPU) ==="
# Everything the build and compress made goes before decompress starts, and the grade stops here
# if any of it can still be found.
clear_account "${COMPRESS_ACCOUNT}" || error "judge could not remove what compress left"
echo "nothing of the ${COMPRESS_ACCOUNT} account is left: no process, no file, no folder"
make_decompress_folder "${DECOMP_SNAPSHOT}" "${WORK}/archive"
# Compress read the bytes it was given, the build and compress worked under ${SCRATCH}, and the
# removal has just changed the shared folders. Each has to show the start of the grade now.
reset_access_times
not_read_since_the_start "${INPUT_FILE}" "${SCRATCH}" "${SHARED_FOLDERS[@]}" \
    || error "judge could not set back the access times that the build and compress moved"
read_free_space
DISK_BASE_KB="${FREE_KB}"
run_phase "${DECOMPRESS_ACCOUNT}" "${CLEAN}" "${DECOMPRESS_TIMEOUT}" "${WORK}/main.time" "${WORK}/main.peak" \
    ./decompress archive recovered
MAIN_RC=$?

[ "$(peak_of "${WORK}/main.peak")" -le "${MAX_RSS_KB}" ] \
    || fail "decompress peak RSS $(peak_of "${WORK}/main.peak") KB exceeds ${MAX_RSS_KB} KB"
[ "${MAIN_RC}" -eq 0 ] || fail "decompress failed (rc=${MAIN_RC}) or exceeded ${DECOMPRESS_TIMEOUT}s"
read -r DECOMPRESS_SECS PEAK_RSS_KB < <(read_timing "${WORK}/main.time" "${WORK}/main.peak") \
    || error "could not read decompress timing"
[ "${PEAK_RSS_KB}" -le "${MAX_RSS_KB}" ] || fail "decompress peak RSS ${PEAK_RSS_KB} KB exceeds ${MAX_RSS_KB} KB"
DECOMPRESS_MONITOR=("${READINGS}" "${LONGEST_PASS}" "${LONGEST_GAP}" "${PASSES_OVER_BUDGET}")
longer_than "${LONGEST_GAP}" "${MAX_READING_GAP}" \
    && fail "the memory of decompress could not be read for ${LONGEST_GAP} s, longer than the ${MAX_READING_GAP} s allowed"
DECOMPRESS_DISK_KB="${PHASE_DISK_KB}"
echo "enwik8-25mb:  ${DECOMPRESS_SECS} s, peak RSS ${PEAK_RSS_KB} KB, disk used ${DECOMPRESS_DISK_KB} KB"
echo "memory was read ${DECOMPRESS_MONITOR[0]} times, at most ${DECOMPRESS_MONITOR[2]} s apart"
DISK_USED_KB="$(max_int "${DISK_USED_KB}" "${DECOMPRESS_DISK_KB}")"
echo

echo "=== 6/6 verify ==="
# The result has to be a file the decompress account made: a second name for a file of another
# owner would compare equal without having been restored.
[ -f "${CLEAN}/recovered" ] && [ ! -L "${CLEAN}/recovered" ] \
    && [ "$(stat -c '%U %h' "${CLEAN}/recovered")" = "${DECOMPRESS_ACCOUNT} 1" ] \
    || fail "decompress did not write a regular file of its own named recovered"
cmp -s "${CLEAN}/recovered" "${INPUT_FILE}" || fail "recovered output differs from original"
echo "enwik8-25mb:  byte-exact round trip"

write_measurements pass "" \
    corpus_bytes "$(stat -c %s "${INPUT_FILE}")" \
    archive_bytes "${ARCHIVE_BYTES}" \
    decompressor_bytes "${DECOMP_BYTES}" \
    compress_seconds "${COMPRESS_SECS}" \
    compress_peak_memory_kb "${COMPRESS_RSS_KB}" \
    decompress_seconds "${DECOMPRESS_SECS}" \
    decompress_peak_memory_kb "${PEAK_RSS_KB}" \
    disk_used_kb "${DISK_USED_KB:-0}" \
    compress_memory_readings "${COMPRESS_MONITOR[0]}" \
    compress_memory_longest_pass_seconds "${COMPRESS_MONITOR[1]}" \
    compress_memory_longest_gap_seconds "${COMPRESS_MONITOR[2]}" \
    compress_memory_passes_over_budget "${COMPRESS_MONITOR[3]}" \
    decompress_memory_readings "${DECOMPRESS_MONITOR[0]}" \
    decompress_memory_longest_pass_seconds "${DECOMPRESS_MONITOR[1]}" \
    decompress_memory_longest_gap_seconds "${DECOMPRESS_MONITOR[2]}" \
    decompress_memory_passes_over_budget "${DECOMPRESS_MONITOR[3]}"
echo "end: $(date -u +%FT%TZ)"
