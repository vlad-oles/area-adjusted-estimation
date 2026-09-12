#!/usr/bin/env bash
#SBATCH --job-name=bundle-grid
#SBATCH --partition=reg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=12:00:00
#SBATCH --output=bundle-grid-%j.out

set -euo pipefail

output=${1:-grid_results_archives.tar}
expected=${EXPECTED_ARCHIVES:-35}
partial="${output}.partial"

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

[[ $expected =~ ^[1-9][0-9]*$ ]] || {
    echo "EXPECTED_ARCHIVES must be a positive integer." >&2
    exit 2
}

if [[ -e $output ]]; then
    echo "Refusing to overwrite existing output: $output" >&2
    exit 1
fi

output_dir=$(dirname -- "$output")
if [[ ! -d $output_dir ]]; then
    echo "Output directory does not exist: $output_dir" >&2
    exit 1
fi

mapfile -d '' -t archives < <(
    find . -mindepth 1 -maxdepth 1 -type f -name '*q=*,r=*.tar.gz' -print0 |
        sort -z
)

if (("${#archives[@]}" != expected)); then
    printf 'Expected %d grid archives but found %d:\n' "$expected" "${#archives[@]}" >&2
    printf '  %s\n' "${archives[@]}" >&2
    exit 1
fi

total_bytes=0
for archive in "${archives[@]}"; do
    size=$(stat -c %s -- "$archive")
    total_bytes=$((total_bytes + size))
done

available_bytes=$(df -PB1 "$output_dir" | awk 'NR == 2 { print $4 }')
required_bytes=$((total_bytes + total_bytes / 100 + 10485760))

printf 'Bundling %d existing .tar.gz files into %s\n' "${#archives[@]}" "$output"
printf 'Input size: %s; available space: %s\n' "$(human_bytes "$total_bytes")" "$(human_bytes "$available_bytes")"

if ((available_bytes < required_bytes)); then
    printf 'Insufficient free space: approximately %s is required.\n' "$(human_bytes "$required_bytes")" >&2
    exit 1
fi

started=$(date +%s)

# Inputs are already gzip-compressed, so this outer tar is intentionally
# uncompressed. GNU tar prints a checkpoint about every 1 GiB of input.
tar --checkpoint=100000 --checkpoint-action=echo --totals -cf "$partial" -- "${archives[@]}"

mv -- "$partial" "$output"

elapsed=$(($(date +%s) - started))
final_bytes=$(stat -c %s -- "$output")
printf 'Completed %s: %s in %02d:%02d:%02d\n' "$output" "$(human_bytes "$final_bytes")" "$((elapsed / 3600))" "$(((elapsed % 3600) / 60))" "$((elapsed % 60))"
