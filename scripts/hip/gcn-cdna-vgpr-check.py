#!/usr/bin/env python3

import os
import sys
from collections import defaultdict
import re


def parse_log_file(filepath):
    functions = defaultdict(lambda: {'vgprs': 0, 'spill': 0, 'occupancy': 0, 'location': ''})
    func_stack = []

    try:
        with open(filepath, 'r') as f:
            for line in f:
                # Match function name lines
                func_match = re.search(r'(?:remark: )?([^:]+):(\d+):\d+: Function Name: (\S+)', line)
                if func_match:
                    location = func_match.group(1) + ':' + func_match.group(2)
                    func_name = func_match.group(3)
                    # Extract just the filename and line number
                    parts = location.split('/')
                    short_location = parts[-1] if len(parts) > 0 else location
                    functions[func_name]['location'] = short_location
                    # Push function onto stack with its location
                    func_stack.append({'name': func_name, 'location': location})
                    continue

                # Match VGPR usage lines (only if we have functions in stack)
                vgpr_match = re.search(r'(?:remark: )?([^:]+):(\d+):\d+:\s+VGPRs: (\d+)', line)
                if vgpr_match:
                    location = vgpr_match.group(1) + ':' + vgpr_match.group(2)
                    # Find the most recent function with matching location
                    for i in range(len(func_stack) - 1, -1, -1):
                        if func_stack[i]['location'] == location:
                            functions[func_stack[i]['name']]['vgprs'] = int(vgpr_match.group(3))
                            break
                    continue

                spill_match = re.search(r'(?:remark: )?([^:]+):(\d+):\d+:\s+VGPRs Spill: (\d+)', line)
                if spill_match:
                    location = spill_match.group(1) + ':' + spill_match.group(2)
                    # Find the most recent function with matching location
                    for i in range(len(func_stack) - 1, -1, -1):
                        if func_stack[i]['location'] == location:
                            functions[func_stack[i]['name']]['spill'] = int(spill_match.group(3))
                            break
                    continue
                occupancy_match = re.search(r'(?:remark: )?([^:]+):(\d+):\d+:\s+Occupancy \[waves/SIMD\]: (\d+)', line)
                if occupancy_match:
                    location = occupancy_match.group(1) + ':' + occupancy_match.group(2)
                    for i in range(len(func_stack) - 1, -1, -1):
                        if func_stack[i]['location'] == location:
                            functions[func_stack[i]['name']]['occupancy'] = int(occupancy_match.group(3))
                            break
                    continue

    except FileNotFoundError:
        print(f"Error: File {filepath} not found", file=sys.stderr)  # noqa: NP100
        sys.exit(1)

    return functions


def main():
    if len(sys.argv) < 2:
        print("Usage: ./vgpr_check.py <log_file>", file=sys.stderr)  # noqa: NP100
        sys.exit(1)

    log_file = sys.argv[1]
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

    ignored_counts = defaultdict(int)
    for func_name, data in sorted(functions.items()):
        total_vgprs = int(data['vgprs']) + int(data['spill'])
        if total_vgprs <= 256:
            continue
        location = data.get('location', log_file)
        if ignored(func_name):
            ignored_counts[location] += 1
            continue
        found_issues = True
        print(f"\033[91m{location}: {func_name} - Total VGPRs: {total_vgprs} ({data['vgprs']} + {data['spill']})\033[0m")  # noqa: NP100
    if ignored_counts:
        print("Ignored upstream kernels: " + ', '.join(f"{k}: {v}" for k, v in sorted(ignored_counts.items())))  # noqa: NP100
    summary = [
        "## HIP VGPR check (gfx1100)",
        "",
        f"Checked {len(functions)} kernels; threshold: 256 (VGPRs + spill).",
        "",
        "| Status | Location | VGPRs | Spill | Total | Waves/SIMD | Kernel |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    over = [(name, data) for name, data in sorted(functions.items())
            if int(data['vgprs']) + int(data['spill']) > 256]
    for name, data in over:
        if ignored(name):
            continue
        total = int(data['vgprs']) + int(data['spill'])
        summary.append(
            f"| **FAIL** | {data['location']} | {data['vgprs']} | {data['spill']} | {total} | {data['occupancy']} | `{name}` |"
        )
    if not any(not ignored(name) for name, _ in over):
        summary.append("| PASS | - | - | - | - | - | - |")
    if ignored_counts:
        summary.append("")
        summary.append("Ignored upstream kernels: " + ', '.join(f"{k}: {v}" for k, v in sorted(ignored_counts.items())))
    spills = sum(1 for data in functions.values() if data['spill'])
    max_vgprs = max(data['vgprs'] for data in functions.values())
    summary += [
        "",
        f"Kernels with VGPR spill: {spills}; max VGPRs: {max_vgprs}.",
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
