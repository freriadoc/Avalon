#!/usr/bin/env python3

import argparse
import os
import sys
from collections import defaultdict
import re


# Absolute Windows paths carry a drive colon (C:\\... / D:/...); allow one such colon.
LOC = r'(?:remark: )?([^:\n]+(?::[\\/][^:\n]+)?):(\d+):\d+:'


def parse_log_file(filepath):
    functions = defaultdict(lambda: {'vgprs': 0, 'spill': 0, 'occupancy': 0, 'lds': 0, 'location': ''})
    func_stack = []

    try:
        with open(filepath, 'r') as f:
            for line in f:
                # Match function name lines
                func_match = re.search(LOC + r' Function Name: (\S+)', line)
                if func_match:
                    location = func_match.group(1) + ':' + func_match.group(2)
                    func_name = func_match.group(3)
                    # Extract just the filename and line number
                    parts = re.split(r'[\\/]', location)
                    short_location = parts[-1] if len(parts) > 0 else location
                    functions[func_name]['location'] = short_location
                    # Push function onto stack with its location
                    func_stack.append({'name': func_name, 'location': location})
                    continue

                # Match VGPR usage lines (only if we have functions in stack)
                vgpr_match = re.search(LOC + r'\s+VGPRs: (\d+)', line)
                if vgpr_match:
                    location = vgpr_match.group(1) + ':' + vgpr_match.group(2)
                    # Find the most recent function with matching location
                    for i in range(len(func_stack) - 1, -1, -1):
                        if func_stack[i]['location'] == location:
                            functions[func_stack[i]['name']]['vgprs'] = int(vgpr_match.group(3))
                            break
                    continue

                spill_match = re.search(LOC + r'\s+VGPRs Spill: (\d+)', line)
                if spill_match:
                    location = spill_match.group(1) + ':' + spill_match.group(2)
                    # Find the most recent function with matching location
                    for i in range(len(func_stack) - 1, -1, -1):
                        if func_stack[i]['location'] == location:
                            functions[func_stack[i]['name']]['spill'] = int(spill_match.group(3))
                            break
                    continue
                occupancy_match = re.search(LOC + r'\s+Occupancy \[waves/SIMD\]: (\d+)', line)
                if occupancy_match:
                    location = occupancy_match.group(1) + ':' + occupancy_match.group(2)
                    for i in range(len(func_stack) - 1, -1, -1):
                        if func_stack[i]['location'] == location:
                            functions[func_stack[i]['name']]['occupancy'] = int(occupancy_match.group(3))
                            break
                    continue
                lds_match = re.search(LOC + r'\s+LDS Size \[bytes/block\]: (\d+)', line)
                if lds_match:
                    location = lds_match.group(1) + ':' + lds_match.group(2)
                    for i in range(len(func_stack) - 1, -1, -1):
                        if func_stack[i]['location'] == location:
                            functions[func_stack[i]['name']]['lds'] = int(lds_match.group(3))
                            break
                    continue
    except FileNotFoundError:
        print(f"Error: File {filepath} not found", file=sys.stderr)  # noqa: NP100
        sys.exit(1)

    return functions


def main():
    parser = argparse.ArgumentParser(description="Check gfx1100 VGPR spills and occupancy from clang resource remarks")
    parser.add_argument('log_file')
    parser.add_argument('--threshold', type=int, default=256, help='hard VGPRs + spill fail threshold (architectural spill ceiling); any spill also fails')
    parser.add_argument('--watch-vgpr', type=int, default=192, help='watch kernels at or above this VGPRs + spill total')
    parser.add_argument('--watch-waves', type=int, default=4, help='watch kernels at or below this occupancy (waves/SIMD)')
    args = parser.parse_args()

    log_file = args.log_file
    # Upstream kernel families with known VGPR spills; prefix match tolerates template changes.
    ignored_upstream = (
        '_ZL21gated_linear_attn_f32',
        '_ZL13rwkv_wkv7_f32',
        '_ZL12rwkv_wkv_f32',
        '_ZL9mul_mat_q',
        '_ZL13mul_mat_vec_q',
        '_ZL18flash_attn_ext_f16',
        '_ZL18flash_attn_ext_vec',
        '_ZL15flash_attn_tile',
    )
    # Avalon kernels accepted despite spills, with justification. Keep empty so
    # Avalon spills stay visible until fixed.
    ignored_avalon = set()

    def ignored(name):
        return name.startswith(ignored_upstream) or name in ignored_avalon

    functions = parse_log_file(log_file)
    if not functions:
        print(f"Error: no kernel resource remarks parsed from {log_file}", file=sys.stderr)  # noqa: NP100
        sys.exit(1)
    print(f"Checked {len(functions)} kernels")  # noqa: NP100
    found_issues = False

    def total_of(data):
        return int(data['vgprs']) + int(data['spill'])

    ignored_counts = defaultdict(int)
    fails = []
    for func_name, data in sorted(functions.items()):
        total = total_of(data)
        if total <= args.threshold and int(data['spill']) == 0:
            continue
        location = data.get('location', log_file)
        if ignored(func_name):
            ignored_counts[location] += 1
            continue
        fails.append((func_name, data, total))
        found_issues = True
        print(f"\033[91m{location}: {func_name} - Total VGPRs: {total} ({data['vgprs']} + {data['spill']})\033[0m")  # noqa: NP100
    if ignored_counts:
        print("Ignored upstream kernels: " + ', '.join(f"{k}: {v}" for k, v in sorted(ignored_counts.items())))  # noqa: NP100

    fail_names = {name for name, _, _ in fails}
    # Near-cliff watch: passes the hard gate but sits close to it or at low occupancy.
    watch = [(name, data) for name, data in sorted(functions.items())
             if name not in fail_names and not ignored(name)
             and (total_of(data) >= args.watch_vgpr
                  or (data['occupancy'] and data['occupancy'] <= args.watch_waves))]
    watch.sort(key=lambda x: (-total_of(x[1]), x[1]['occupancy']))

    summary = [
        "## HIP VGPR check (gfx1100)",
        "",
        f"Checked {len(functions)} kernels; hard gate: total > {args.threshold} (VGPRs + spill) or any VGPRs Spill.",
        "",
        "| Status | Location | VGPRs | Spill | Total | Waves/SIMD | LDS | Kernel |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, data, total in fails:
        summary.append(
            f"| **FAIL** | {data['location']} | {data['vgprs']} | {data['spill']} | {total} | "
            f"{data['occupancy']} | {data['lds']} | `{name}` |"
        )
    if not fails:
        summary.append("| PASS | - | - | - | - | - | - | - |")

    # Per-file rollup: where kernel count, spills, and low occupancy concentrate.
    by_file = defaultdict(lambda: {'kernels': 0, 'spills': 0, 'max_total': 0, 'min_waves': 99})
    for name, data in functions.items():
        r = by_file[data['location']]
        r['kernels'] += 1
        r['spills'] += 1 if int(data['spill']) > 0 else 0
        r['max_total'] = max(r['max_total'], total_of(data))
        if data['occupancy']:
            r['min_waves'] = min(r['min_waves'], data['occupancy'])
    summary += [
        "",
        "### Per-file rollup (top 15 by kernel count)",
        "",
        "| Location | Kernels | Spills | Max total | Min waves |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for loc, r in sorted(by_file.items(), key=lambda x: -x[1]['kernels'])[:15]:
        summary.append(
            f"| {loc} | {r['kernels']} | {r['spills']} | {r['max_total']} | {r['min_waves']} |"
        )

    # Watch tier: report only by default; visible drift toward the spill cliff.
    summary += [
        "",
        "### Near-cliff watch (report only)",
        "",
        f"{len(watch)} kernels at total >= {args.watch_vgpr} or waves/SIMD <= {args.watch_waves} "
        "that pass the hard gate; top 15 by total:",
        "",
        "| Location | VGPRs | Spill | Total | Waves/SIMD | LDS | Kernel |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, data in watch[:15]:
        summary.append(
            f"| {data['location']} | {data['vgprs']} | {data['spill']} | {total_of(data)} | "
            f"{data['occupancy']} | {data['lds']} | `{name}` |"
        )

    if ignored_counts:
        summary.append("")
        summary.append("Ignored upstream kernels: " + ', '.join(f"{k}: {v}" for k, v in sorted(ignored_counts.items())))
    spills = sum(1 for data in functions.values() if data['spill'])
    max_vgprs = max(data['vgprs'] for data in functions.values())
    summary += [
        "",
        f"Kernels with VGPR spill: {spills}; max VGPRs: {max_vgprs}.",
        "",
        "Full compiler remarks: `metrics.log` in the `hip-vgpr-metrics` workflow artifact.",
    ]
    summary_text = '\n'.join(summary) + '\n'
    summary_path = os.path.join(os.path.dirname(os.path.abspath(log_file)), 'vgpr-summary.md')
    with open(summary_path, 'w') as f:
        f.write(summary_text)
    step_summary = os.environ.get('GITHUB_STEP_SUMMARY')
    if step_summary:
        with open(step_summary, 'a') as f:
            f.write(summary_text)

    sys.exit(1 if found_issues else 0)


if __name__ == "__main__":
    main()
