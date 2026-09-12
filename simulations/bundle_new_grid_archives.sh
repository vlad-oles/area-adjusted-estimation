#!/usr/bin/env bash
#SBATCH --job-name=bundle-new-grid
#SBATCH --partition=reg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=168:00:00
#SBATCH --output=bundle-new-grid-%j.out

set -euo pipefail

output=${1:-new_grid_results_archives.tar}
partial="${output}.partial"
# r is the mapped rare-class proportion; q is omitted/mapped rare-class area.
new_r=0.008102046062972126
new_q=0.5794698840965228
# Existing historical directories can be bundled with GRID_NOTATION=legacy.
case ${GRID_NOTATION:-current} in
    current) stored_q=$new_q; stored_r=$new_r ;;
    legacy) stored_q=$new_r; stored_r=$new_q ;;
    *) echo "GRID_NOTATION must be current or legacy." >&2; exit 2 ;;
esac
expected=11
expected_replications=10000

human_bytes() {
    if command -v numfmt >/dev/null 2>&1; then
        numfmt --to=iec-i --suffix=B "${1:-0}"
    else
        awk -v bytes="${1:-0}" 'BEGIN {
            split("B KiB MiB GiB TiB PiB", units, " ")
            unit = 1
            while (bytes >= 1024 && unit < 6) {
                bytes /= 1024
                unit++
            }
            printf "%.1f %s", bytes, units[unit]
        }'
    fi
}

if [[ -e $output ]]; then
    echo "Refusing to overwrite existing output: $output" >&2
    exit 1
fi

if [[ -e $partial ]]; then
    echo "Refusing to overwrite existing partial output: $partial" >&2
    exit 1
fi

output_dir=$(dirname -- "$output")
if [[ ! -d $output_dir ]]; then
    echo "Output directory does not exist: $output_dir" >&2
    exit 1
fi

mapfile -d '' -t directories < <(
    find . -mindepth 1 -maxdepth 1 -type d \
        \( -name "*q=${stored_q},r=*" -o \
           -name "*q=*,r=${stored_r}" \) -print0 |
        sort -z
)

if (("${#directories[@]}" != expected)); then
    printf 'Expected %d new grid directories but found %d:\n' "$expected" "${#directories[@]}" >&2
    printf '  %s\n' "${directories[@]}" >&2
    exit 1
fi

started=$(date +%s)
archives=()
for directory in "${directories[@]}"; do
    archive="${directory}.tar.gz"
    archive_partial="${archive}.partial"
    if [[ -f $archive ]]; then
        printf 'Skipping existing archive: %s\n' "$archive"
    else
        if [[ -e $archive ]]; then
            echo "Archive path exists but is not a regular file: $archive" >&2
            exit 1
        fi
        if [[ -e $archive_partial ]]; then
            echo "Refusing to overwrite existing partial archive: $archive_partial" >&2
            exit 1
        fi
        for ((replication = 0; replication < expected_replications; replication++)); do
            replication_path="${directory}/replication_${replication}.csv"
            if [[ ! -s $replication_path ]]; then
                echo "Missing or empty replication output: $replication_path" >&2
                exit 1
            fi
        done
        printf 'Compressing %s into %s\n' "$directory" "$archive"
        tar -czf "$archive_partial" -- "$directory"
        mv -- "$archive_partial" "$archive"
    fi
    archives+=("$archive")
done

total_bytes=0
for archive in "${archives[@]}"; do
    size=$(stat -c %s -- "$archive")
    total_bytes=$((total_bytes + size))
done

available_bytes=$(df -PB1 "$output_dir" | awk 'NR == 2 { print $4 }')
required_bytes=$((total_bytes + total_bytes / 100 + 10485760))

printf 'Bundling %d new grid archives into %s\n' "${#archives[@]}" "$output"
printf 'Input size: %s; available space: %s\n' \
    "$(human_bytes "$total_bytes")" "$(human_bytes "$available_bytes")"

if ((available_bytes < required_bytes)); then
    printf 'Insufficient free space: approximately %s is required.\n' \
        "$(human_bytes "$required_bytes")" >&2
    exit 1
fi

# Inputs are already gzip-compressed, so the outer tar is intentionally
# uncompressed. GNU tar prints a checkpoint about every 1 GiB of input.
tar --checkpoint=100000 --checkpoint-action=echo --totals \
    -cf "$partial" -- "${archives[@]}"

mv -- "$partial" "$output"

elapsed=$(($(date +%s) - started))
final_bytes=$(stat -c %s -- "$output")
printf 'Completed %s: %s in %02d:%02d:%02d\n' \
    "$output" "$(human_bytes "$final_bytes")" \
    "$((elapsed / 3600))" "$(((elapsed % 3600) / 60))" "$((elapsed % 60))"
