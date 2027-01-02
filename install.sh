#!/usr/bin/env bash
# Avalon installer (Linux, ROCm or CUDA): checks the machine, builds llama-server for the detected GPU, downloads a model with
# its draft and, for the two Qwen models, a vision projector, verifies every file against its SHA-256 on Hugging
# Face and installs an `avalon-server` launcher. Models: Qwen3.8-Flash-Next (~89 GiB), Qwen4-35B-A3B (~39 GiB), its KF4
# version for NVIDIA cards (~35 GiB) and Muse Glimmer 1.5 30B (~17 GiB).
#
#   curl -fsSL https://raw.githubusercontent.com/freriadoc/Avalon/main/install.sh | bash
#   or, from a clone: ./install.sh
#
# Settings (environment): AVALON_BACKEND (rocm or cuda; found by default, ROCm first), CUDA_HOME (the CUDA toolkit, when
# nvcc is not in the PATH), CUDA_ARCHS (skip the detection, e.g. 86), AVALON_MODEL (qwen3.8, qwen4, qwen4-kf4: NVIDIA only, or
# glimmer; asked in a terminal, qwen3.8 otherwise), AVALON_DIR (source
# tree, default ~/Avalon), MODEL_DIR (default ~/Avalon-models/<the model's repository>), BIN_DIR (launcher, default
# ~/.local/bin), AMDGPU_TARGETS (skip the
# detection), SKIP_MODEL=1 (build only), SKIP_VISION=1 (no vision projector: text only), FORCE=1 (go on past a failed
# check), JOBS (build jobs, default nproc), AVALON_TUNE=1 (write the kernel memory settings, sudo), AVALON_DRAFT_VOCAB
# (the MTP draft's vocabulary, data/draft-vocab: auto, en-fr, cjk, latin, fr, cyrillic, arabic, en or full; asked in a terminal,
# auto otherwise; also read by the launcher at each start), SKIP_LANGFIX=1 (Qwen4: not the language-fix LoRA, an option of
# the launcher, AVALON_LANGFIX), AVALON_HC_BF16=1 (Qwen4: the hyper-connection FFN weights in BF16, the published
# model's before Dec 14, in place of Q8_0), AVALON_HRX (1: AMD's HRX runtime in place of ROCm's, faster but still experimental,
# preloaded by the launcher; 0: ROCm's; asked in a terminal, 1 otherwise on RDNA3 and RDNA4; also read by the launcher at each start).
set -euo pipefail

REPO_URL=https://github.com/freriadoc/Avalon
AVALON_DIR=${AVALON_DIR:-$HOME/Avalon}
BIN_DIR=${BIN_DIR:-$HOME/.local/bin}
JOBS=${JOBS:-$(nproc)}
ROCM=${ROCM_PATH:-/opt/rocm}

say()  { printf '\033[1m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[33mwarning: %s\033[0m\n' "$*" >&2; }
fail() {
    printf '\033[31merror: %s\033[0m\n' "$*" >&2
    if [ "${FORCE:-0}" = 1 ]; then warn "FORCE=1: going on"; else exit 1; fi
}

# ---------------------------------------------------------------------------------------------------------------------
# The GPU's toolkit: AVALON_BACKEND, else ROCm when it is installed, else CUDA when nvidia-smi lists a card
BACKEND=${AVALON_BACKEND:-}
if [ -z "$BACKEND" ]; then
    BACKEND=rocm
    if [ ! -x "$ROCM/bin/rocminfo" ] && [ -z "${AMDGPU_TARGETS:-}" ] && nvidia-smi -L 2>/dev/null | grep -q '^GPU '; then BACKEND=cuda; fi
fi
case "$BACKEND" in rocm|cuda) ;; *) fail "AVALON_BACKEND=$BACKEND: rocm or cuda"; BACKEND=rocm ;; esac

# ---------------------------------------------------------------------------------------------------------------------
# The model: AVALON_MODEL, else a question in the terminal (also under `curl | bash`), else Qwen3.8
if [ -z "${AVALON_MODEL:-}" ] && [ "${SKIP_MODEL:-0}" != 1 ] && { exec 3</dev/tty; } 2>/dev/null; then
    printf '\033[1mWhich model?\033[0m\n'
    printf '  1) Qwen3.8-Flash-Next  512 experts, ~89 GiB of files, 20 GB GPU + 16 GB of RAM or more (the reference)\n'
    printf '  2) Qwen4-35B-A3B       HQ IQ5_K, 256 experts, ~39 GiB of files, 20 GB GPU + 64 GB of RAM (measured there only)\n'
    printf '  3) Muse Glimmer 1.5    dense 30B, ~17 GiB of files, all on a GPU of 20 GB or more\n'
    [ "$BACKEND" = cuda ] &&
    printf '  4) Qwen4-35B-A3B KF4   NVIDIA only: faster than 2), less faithful, ~35 GiB of files, 24 GB GPU (RTX 30 or later)\n'
    printf 'Choice [1]: '
    read -r choice <&3 || choice=
    exec 3<&-
    case "$choice" in
        2|qwen4) AVALON_MODEL=qwen4 ;;
        3|glimmer) AVALON_MODEL=glimmer ;;
        4|qwen4-kf4) AVALON_MODEL=qwen4-kf4 ;;
        *) AVALON_MODEL=qwen3.8 ;;
    esac
fi
AVALON_MODEL=${AVALON_MODEL:-qwen3.8}
# the server's options and the draft's, unless the model says otherwise below; VOCAB_LIST=0: a draft without a vocabulary list
ARGS="-c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1"
DRAFT_ARGS="-ctkd q8_0 -ctvd q8_0"; VOCAB_LIST=1; MIN_VRAM_MIB=19000; CONTEXT="256k"
case "$AVALON_MODEL" in
    qwen3.8|qwen38)
        AVALON_MODEL=qwen3.8
        MODEL_NAME=Qwen3.8-Flash-Next
        HF_REPO=freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF
        MODEL_GIB=89; DISK_GIB=98
        MAIN_GGUF=Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033.gguf
        # the MTP head is in the model's repository, without an LM head of its own: it takes the target's, cut to the
        # draft vocabulary at load
        MTP_REPO=; MTP_GGUF=MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-nohead.gguf
        # the repository's files not downloaded: the former MTP head (with its own LM head cut to 65,536 tokens), for
        # older launchers
        SKIP_FILES="MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf"
        SPEC="--spec-type ngram-simple,draft-mtp -ubd 256"
        ENVS=
        # the vision projector: the Avalon GGUF has none, Unsloth's works with it as it is (docs/vision.md)
        MMPROJ_REPO=unsloth/Qwen3.8-Flash-Next-GGUF
        MMPROJ=mmproj-F16.gguf
        LORA_REPO=; LORA=
        ;;
    qwen4)
        MODEL_NAME=Qwen4-35B-A3B
        HF_REPO=freriadoc/Qwen4-35B-A3B-Avalon-GGUF
        MODEL_GIB=39; DISK_GIB=44
        MAIN_GGUF=Qwen4-35B-A3B-Avalon-HQ-IQ5K-00001-of-00003.gguf
        # the hyper-connection FFN weights (hc_ffn_*, 120 tensors, all in shards 1 and 2) in Q8_0 by default, as on the
        # attention side (#148, bilboquet and valantur: decode step -2.4 to -4.8 % on an RX 6800 XT, generation +3 to
        # +5.7 % on an RX 7800 XT, step -1.5 % on an RX 7900 XT; KL to BF16 +0.0027 on 23k positions); AVALON_HC_BF16=1
        # takes the BF16 ones, hc-bf16/ in the repository (shards 1 and 2; shard 3, shared, through a link)
        HC_BF16_FILES="hc-bf16/Qwen4-35B-A3B-Avalon-HQ-IQ5K-00001-of-00003.gguf hc-bf16/Qwen4-35B-A3B-Avalon-HQ-IQ5K-00002-of-00003.gguf"
        # ggml-org's Q8_0 MTP head (its BF16 one aborts at load) without its embeddings and LM head (the target's, the LM
        # head cut to the draft vocabulary at load), in the model's repository; Avalon's default draft (a variable length
        # up to 4): faster than a fixed 2 tokens on code and reasoning since the draft vocabulary and HRX (#162)
        MTP_REPO=; MTP_GGUF=MTP/mtp-Qwen4-35B-A3B-shared-Q8_0.gguf
        if [ "${AVALON_HC_BF16:-0}" = 1 ]; then
            SKIP_FILES="Qwen4-35B-A3B-Avalon-HQ-IQ5K-00001-of-00003.gguf Qwen4-35B-A3B-Avalon-HQ-IQ5K-00002-of-00003.gguf"
            MAIN_GGUF=hc-bf16/$MAIN_GGUF
        else
            SKIP_FILES=$HC_BF16_FILES
        fi
        SPEC="--spec-type draft-mtp --spec-draft-n-max 4 -ubd 1024"
        # the cache takes experts of 256 KiB and more (Qwen4's down projections are ~0.7 MiB): the measured setting
        ENVS="export GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB=\${GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB:-256}"
        # the vision projector: the Avalon GGUF has none; ggml-org's Q8_0 works with it as it is and takes 0.6 GB of RAM
        # instead of 0.9 for Unsloth's F16 (docs/vision.md)
        MMPROJ_REPO=ggml-org/Qwen4-35B-A3B-GGUF
        MMPROJ=mmproj-Qwen4-35B-A3B-Q8_0.gguf
        # LPFchan's LoRA on the LM head (output.weight, 18 MB, Apache 2.0) against Qwen4's drift into Chinese characters
        # in other languages: an option of the launcher (AVALON_LANGFIX), off by default. Measured here (9 Dec.): answers
        # with Han characters outside Japanese 7 of 18 -> 1 of 18, perplexity +0.9 % on Strata's quality set (+3.4 % on
        # its docs, -0.3 % on its multilingual part), generation equal
        LORA_REPO=LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA
        LORA=qwen4-35b-a3b-multilingual-fix.gguf
        ;;
    qwen4-kf4)
        # Qwen4 with its experts in KF4 tiles, a layout only the NVIDIA kernels read (tensor cores, Ampere and later)
        [ "$BACKEND" = cuda ] || { echo "error: AVALON_MODEL=qwen4-kf4 is for NVIDIA cards only: take qwen4" >&2; exit 1; }
        MODEL_NAME="Qwen4-35B-A3B KF4"
        HF_REPO=freriadoc/Qwen4-35B-A3B-Avalon-KF4-GGUF
        MODEL_GIB=35; DISK_GIB=40; MIN_VRAM_MIB=23000
        MAIN_GGUF=Qwen4-35B-A3B-Avalon-KF4-00001-of-00003.gguf
        MTP_REPO=freriadoc/Qwen4-35B-A3B-Avalon-GGUF; MTP_GGUF=MTP/mtp-Qwen4-35B-A3B-shared-Q8_0.gguf
        SKIP_FILES=
        SPEC="--spec-type draft-mtp --spec-draft-n-max 4 -ubd 1024"
        ENVS="export GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB=\${GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB:-256}"
        MMPROJ_REPO=ggml-org/Qwen4-35B-A3B-GGUF
        MMPROJ=mmproj-Qwen4-35B-A3B-Q8_0.gguf
        LORA_REPO=LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA
        LORA=qwen4-35b-a3b-multilingual-fix.gguf
        ;;
    glimmer)
        # dense: the model and its DFlash2 drafter on the card, Meta's own files, Avalon's default draft tree
        MODEL_NAME="Muse Glimmer 1.5 30B"
        HF_REPO=meta-models/Muse-Glimmer-1.5-30B-GGUF
        MODEL_GIB=17; DISK_GIB=20; CONTEXT="128k"
        MAIN_GGUF=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
        MTP_REPO=; MTP_GGUF=dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
        SKIP_FILES="mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
        SPEC="--spec-type draft-dflash"
        ARGS="-c 131072 -fa on --jinja --parallel 1"; DRAFT_ARGS=; VOCAB_LIST=0
        ENVS=
        MMPROJ_REPO=; MMPROJ=; LORA_REPO=; LORA=
        ;;
    *) echo "error: AVALON_MODEL=$AVALON_MODEL: qwen3.8, qwen4, qwen4-kf4 or glimmer" >&2; exit 1 ;;
esac
MODEL_DIR=${MODEL_DIR:-$HOME/Avalon-models/${HF_REPO#*/}}
echo "model: $MODEL_NAME ($HF_REPO)"

# The MTP draft's vocabulary: the draft proposes only the tokens of a list (data/draft-vocab, Strata's lists), its LM head
# cut to them at load (--spec-draft-vocab): a smaller head is faster, a token outside it is never drafted.
# draft_vocab_script and draft_vocab_auto: Strata's choice by the computer's languages (strata_control/drafting.py,
# script_of_language and vocab_for_languages), the launcher's `auto`; but French and English (and no locale) take en-fr,
# drluoto's FR-Spec list with Strata's French tokens: Strata's lists, built on a smaller English base, drafted ~3 % less
# in English on Qwen3.8 (8 Dec.).
draft_vocab_script() {   # a locale or language tag (fr_FR.UTF-8, sr_RS@latin, zh-Hans) -> cjk, cyrillic, arabic, en-fr, latin or nothing
    local t=${1,,} m= l r
    case "$t" in ''|c|posix|c.*|posix.*) return ;; esac
    case "$t" in *@*) m=${t#*@}; t=${t%%@*} ;; esac
    t=${t%%.*}; t=${t//_/-}; l=${t%%-*}; r="-${t#"$l"}-"
    [ "$l" = fr ] && { echo en-fr; return; }
    case "$r" in *-hans-*|*-hant-*|*-hani-*|*-jpan-*|*-kore-*|*-hang-*|*-hira-*|*-kana-*|*-bopo-*) echo cjk; return ;; esac
    case " zh ja ko yue cmn wuu hak nan gan lzh " in *" $l "*) echo cjk; return ;; esac
    case "$r@$m" in
        *-cyrl-*|*@cyrillic) echo cyrillic; return ;;
        *-arab-*|*@arabic) echo arabic; return ;;
        *-latn-*|*@latin) [ "$l" = en ] || echo latin; return ;;
    esac
    case " ru uk be bg mk sr kk ky tg mn tt ba cv ce os sah ab av kv udm " in *" $l "*) echo cyrillic; return ;; esac
    case " ar fa ur ps sd ckb ug prs " in *" $l "*) echo arabic; return ;; esac
    case " de fr es pt it nl pl cs sk sl hr bs ro hu sv da nb nn no fi et lv lt tr vi id ms ca gl eu af sq is ga cy mt fil tl sw lb fo gd br oc rm eo la uz az tk hsb dsb ast an co fy sc se smn nds wa ln zu xh st tn yo ig ha so mg haw mi sm to " in
        *" $l "*) echo latin ;;
    esac
}
draft_vocab_auto() {   # any Chinese, Japanese or Korean locale keeps cjk; else the first other script's list; else en-fr
    local lg=${LANGUAGE:-} t s first=
    for t in ${lg//:/ } ${LC_ALL:-} ${LC_MESSAGES:-} ${LANG:-} ${LC_CTYPE:-} ${LC_TIME:-} ${LC_NUMERIC:-} ${LC_MONETARY:-}; do
        s=$(draft_vocab_script "$t")
        [ "$s" = cjk ] && { echo cjk; return; }
        [ -z "$first" ] && first=$s
    done
    echo "${first:-en-fr}"
}
VOCABS="auto en-fr cjk latin fr cyrillic arabic en full"
if [ $VOCAB_LIST = 1 ] && [ -z "${AVALON_DRAFT_VOCAB:-}" ] && [ "${SKIP_MODEL:-0}" != 1 ] && { exec 3</dev/tty; } 2>/dev/null; then
    printf '\033[1mWhich languages will the answers be in?\033[0m (the MTP draft proposes only the tokens of a list)\n'
    printf '  1) auto      from this computer'"'"'s languages, at each start (now: %s)\n' "$(draft_vocab_auto)"
    printf '  2) en-fr     English, code, French (70k tokens)\n'
    printf '  3) cjk       English, code, Chinese, Japanese, Korean (106k)\n'
    printf '  4) latin     English, code, German, Spanish, French, Polish... (62k)\n'
    printf '  5) fr        English, code, French (46k, Strata'"'"'s smaller English base)\n'
    printf '  6) cyrillic  English, code, Russian, Ukrainian... (59k)\n'
    printf '  7) arabic    English, code, Arabic (49k)\n'
    printf '  8) en        English and code (41k)\n'
    printf '  9) full      every token (no list: a slower draft)\n'
    printf 'Choice [1]: '
    read -r choice <&3 || choice=
    exec 3<&-
    case "$choice" in [1-9]) AVALON_DRAFT_VOCAB=$(echo $VOCABS | cut -d' ' -f"$choice") ;; *) AVALON_DRAFT_VOCAB=$choice ;; esac
fi
AVALON_DRAFT_VOCAB=${AVALON_DRAFT_VOCAB:-auto}
case " $VOCABS " in *" $AVALON_DRAFT_VOCAB "*) ;; *) fail "AVALON_DRAFT_VOCAB=$AVALON_DRAFT_VOCAB: one of $VOCABS" ;; esac
[ $VOCAB_LIST = 0 ] || echo "MTP draft vocabulary: $AVALON_DRAFT_VOCAB"

# ---------------------------------------------------------------------------------------------------------------------
say "Checking the machine"

[ "$(uname -s)" = Linux ] || fail "Linux only (found $(uname -s))"
# without AVX2 the experts computed on the CPU take generic kernels (AVX-only build on a Zen 2: 76 against 98 t/s, MTP)
grep -qw avx2 /proc/cpuinfo || warn "the CPU has no AVX2: the experts computed on the CPU take slower generic kernels"
for tool in git cmake python3; do
    command -v $tool >/dev/null || fail "$tool not found: install it with your package manager"
done

vram_mib=0
if [ "$BACKEND" = cuda ]; then
# CUDA: the toolkit (nvcc) and the architectures of the cards (compute capability 8.6 -> 86)
NVCC=$(command -v nvcc || true)
for d in "${CUDA_HOME:-}" "${CUDA_PATH:-}" /usr/local/cuda /opt/cuda; do
    [ -z "$NVCC" ] && [ -n "$d" ] && [ -x "$d/bin/nvcc" ] && NVCC=$d/bin/nvcc
done
[ -n "$NVCC" ] || { echo "error: nvcc not found: install the CUDA toolkit (12.8 or later; 13.0 is the measured one), then set CUDA_HOME" >&2; exit 1; }
cuda_ver=$("$NVCC" --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')
echo "CUDA $cuda_ver ($NVCC)"
caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' ' | sort -u || true)
if [ -z "${CUDA_ARCHS:-}" ]; then
    CUDA_ARCHS=
    for c in $caps; do
        a=${c/./}
        [[ $a =~ ^[0-9]+$ ]] || continue
        [ "$a" = 120 ] && a=120a    # RTX 50: the FP4 tensor-core kernels
        CUDA_ARCHS=${CUDA_ARCHS:+$CUDA_ARCHS;}$a
    done
fi
[ -n "$CUDA_ARCHS" ] || { echo "error: nvidia-smi gives no card: check the driver, or set CUDA_ARCHS (86 for an RTX 30, 89 for an RTX 40, 120a for an RTX 50)" >&2; exit 1; }
case ";$CUDA_ARCHS;" in *";120"*)
    case "$cuda_ver" in 12.[0-7]) fail "CUDA $cuda_ver: an RTX 50 needs 12.8 or later" ;; esac ;;
esac
echo "GPU $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | sort -u | tr '\n' ' ')(architectures $CUDA_ARCHS)"
for a in ${CUDA_ARCHS//;/ }; do
    n=${a%[a-z]}
    if [ "$n" -lt 80 ]; then
        [ "$AVALON_MODEL" = qwen4-kf4 ] && { echo "error: KF4 needs an RTX 30 or later: take AVALON_MODEL=qwen4" >&2; exit 1; }
        warn "architecture $a: the tensor-core kernels start at the RTX 30 (80); generic kernels, slower"
    fi
done
[ "$AVALON_MODEL" != qwen3.8 ] || warn "Qwen3.8-Flash-Next does not use the new NVIDIA kernels yet, and was not measured on NVIDIA for version 2"
vram_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1 || true)
[[ $vram_mib =~ ^[0-9]+$ ]] || vram_mib=0
else
# ROCm
if [ ! -x "$ROCM/bin/amdclang++" ] || [ ! -x "$ROCM/bin/rocminfo" ]; then
    fail "ROCm not found in $ROCM. Install ROCm 10.2 (no root: AMD's archive unpacked anywhere, see the README's Build section) or 7.x (amdgpu-install), then set ROCM_PATH"
fi
rocm_ver=$(cat "$ROCM/.info/version" 2>/dev/null | cut -d- -f1 || true)
case "$rocm_ver" in
    10.*) echo "ROCm $rocm_ver" ;;
    7.*) echo "ROCm $rocm_ver (10.2 recommended)" ;;
    "")  warn "ROCm version unknown (tested: 10.2.0, 7.2.4)" ;;
    *)   fail "ROCm $rocm_ver found; Avalon is tested with ROCm 10.2.0 and 7.2.4" ;;
esac

# GPU: RDNA3 (gfx1100 measured; gfx1101 / gfx1102 should work), RDNA4 (gfx1200 / gfx1201: reported working by a user,
# a Radeon AI PRO R9700, not measured here) or RDNA2 (gfx1030: reported working by users, RX 6800 XT, not measured here;
# gfx1031 / gfx1032 should work); APUs and older generations are refused
if [ -z "${AMDGPU_TARGETS:-}" ]; then
    gfx=$("$ROCM/bin/rocminfo" 2>/dev/null | grep -oE '\bgfx[0-9a-f]+\b' | sort -u | tr '\n' ' ' || true)
    for g in gfx1100 gfx1101 gfx1102 gfx1201 gfx1200 gfx1030 gfx1031 gfx1032; do
        case " $gfx " in *" $g "*) AMDGPU_TARGETS=$g; break ;; esac
    done
    if [ -z "${AMDGPU_TARGETS:-}" ]; then
        fail "no RDNA2 / RDNA3 / RDNA4 discrete GPU found (rocminfo reports: ${gfx:-nothing}). Avalon's kernels target gfx1100 - gfx1102, gfx1200 / gfx1201 and gfx1030 - gfx1032"
        AMDGPU_TARGETS=${gfx%% *}
    fi
fi
case "$AMDGPU_TARGETS" in
    gfx1100)         echo "GPU $AMDGPU_TARGETS (RX 7900 XT / XTX: the measured target)" ;;
    gfx1200|gfx1201) warn "GPU $AMDGPU_TARGETS (RDNA4): reported working by a user (R9700), not measured here; some prompt kernels are RDNA3-only" ;;
    gfx1030|gfx1031|gfx1032) warn "GPU $AMDGPU_TARGETS (RDNA2): reported working by users (RX 6800 XT), not measured here; some prompt kernels are RDNA3-only" ;;
    *)               warn "GPU $AMDGPU_TARGETS: should work, not measured (Avalon is tuned on a gfx1100)" ;;
esac

# The HIP runtime: HRX (see below) is the default on the GPUs it supports, RDNA3 and RDNA4; not RDNA2 (#190)
case "$BACKEND:$AMDGPU_TARGETS" in rocm:gfx11*|rocm:gfx12*) HRX_GPU=1 ;; *) HRX_GPU=0 ;; esac
if [ $HRX_GPU = 1 ] && [ -z "${AVALON_HRX:-}" ] && { exec 3</dev/tty; } 2>/dev/null; then
    printf '\033[1mWhich GPU runtime?\033[0m\n'
    printf '  1) HRX   faster, still experimental (AMD): answers +10 %% with Qwen4, +3 to +7 %% with Qwen3.8 and Glimmer (RX 7900 XT)\n'
    printf '  2) ROCm  the one installed on this computer\n'
    printf 'Choice [1] (AVALON_HRX=0 avalon-server goes back to ROCm at any start): '
    read -r choice <&3 || choice=
    exec 3<&-
    case "$choice" in 2|rocm|ROCm) AVALON_HRX=0 ;; *) AVALON_HRX=1 ;; esac
fi
HRX_ASKED=${AVALON_HRX:-}
AVALON_HRX=${AVALON_HRX:-$HRX_GPU}

for f in /sys/class/drm/card*/device/mem_info_vram_total; do
    [ -r "$f" ] || continue
    v=$(( $(cat "$f") / 1048576 )); [ $v -gt $vram_mib ] && vram_mib=$v
done
fi
if [ $vram_mib -gt 0 ]; then
    echo "VRAM $((vram_mib * 1048576 / 1000000000)) GB"
    if [ $vram_mib -lt $MIN_VRAM_MIB ]; then
        case "$AVALON_MODEL" in
            glimmer) warn "less than 20 GB of VRAM: Muse Glimmer is a dense model, all on the card (16.3 GiB at 96k on an RX 7900 XT); it may not fit" ;;
            qwen4-kf4) warn "less than 24 GB of VRAM: KF4 is measured with 24 GB only; AVALON_MODEL=qwen4 is the safe choice" ;;
            *) warn "less than 20 GB of VRAM: the 256k context with MTP may not fit; try -c 65536" ;;
        esac
    fi
    # 12 GB: the load-time reservation does not hold 32,768 tokens (measured on an RTX 4070)
    [ "$BACKEND" = cuda ] && [ $vram_mib -lt 15000 ] && ARGS=${ARGS/-ub 32768/-ub 16384}
fi

# RAM and disk
ram_gib=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / 1048576 ))
echo "RAM $ram_gib GiB"
if [ "$AVALON_MODEL" = glimmer ]; then
    [ $ram_gib -ge 14 ] || warn "$ram_gib GiB of RAM: Muse Glimmer's file (~16 GiB) is read through it at load; measured with 64 GB only"
elif [ "$AVALON_MODEL" = qwen4 ] || [ "$AVALON_MODEL" = qwen4-kf4 ]; then
    # Qwen4-35B-A3B: its experts (20.5 GB) and its per-layer embedding table (15.4 GB) stay in RAM; measured with 64 GB only
    [ $ram_gib -ge 14 ] || fail "$ram_gib GiB of RAM: too little for Qwen4-35B-A3B (its experts and its embedding table, ~36 GB, are read from RAM)"
    [ $ram_gib -ge 56 ] || warn "$ram_gib GiB of RAM: Qwen4-35B-A3B is measured with 64 GB only; below, what does not fit is read again from the disk"
else
    # The model (~89 GiB) is memory-mapped: what does not fit in RAM is read again from the disk. Measured on the reference
    # machine with the server's RAM capped at 14 GB (a 16 GB machine): MTP generation 90.3 against 99.0 t/s on a short
    # prompt; with 28 GB (a 32 GB machine) the prefill of a new 19k prompt -31 % (889 against 1,283 t/s). Not measured below.
    [ $ram_gib -ge 14 ] || fail "$ram_gib GiB of RAM: Avalon is measured with 16 GB or more (the model is memory-mapped, ~89 GiB)"
    [ $ram_gib -ge 28 ] || warn "$ram_gib GiB of RAM: generation stays close, new long prompts are slower (read again from the disk)"
fi
if [ "${SKIP_MODEL:-0}" != 1 ]; then
    mkdir -p "$MODEL_DIR"
    have=$(du -sk "$MODEL_DIR" 2>/dev/null | cut -f1)
    free=$(( ($(df -Pk "$MODEL_DIR" | awk 'NR == 2 {print $4}') + have) / 1048576 ))
    [ $free -ge $DISK_GIB ] || fail "$free GiB free for $MODEL_DIR: the model needs ~$DISK_GIB GiB (set MODEL_DIR elsewhere)"
fi

# ---------------------------------------------------------------------------------------------------------------------
say "Getting the source"

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || true)
if [ -n "$script_dir" ] && [ -f "$script_dir/ggml/src/ggml-cuda/moe-cache.cu" ]; then
    AVALON_DIR=$script_dir
    echo "using the clone in $AVALON_DIR"
elif [ -d "$AVALON_DIR/.git" ]; then
    echo "updating $AVALON_DIR"
    git -C "$AVALON_DIR" pull --ff-only
else
    git clone --depth 1 "$REPO_URL" "$AVALON_DIR"
fi

# ---------------------------------------------------------------------------------------------------------------------
say "Building llama-server for ${CUDA_ARCHS:-${AMDGPU_TARGETS:-}} (10 – 30 minutes)"

if [ "$BACKEND" = cuda ]; then
    CONFIGURE=(-DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHS" -DCMAKE_CUDA_COMPILER="$NVCC")
else
    CONFIGURE=(-DGGML_HIP=ON -DAMDGPU_TARGETS="$AMDGPU_TARGETS" -DCMAKE_C_COMPILER="$ROCM/bin/amdclang" -DCMAKE_CXX_COMPILER="$ROCM/bin/amdclang++"
        -DCMAKE_PREFIX_PATH="$ROCM" -DCMAKE_HIP_COMPILER="$ROCM/lib/llvm/bin/clang++" -DCMAKE_HIP_FLAGS="-isystem $ROCM/include")
fi
cmake -S "$AVALON_DIR" -B "$AVALON_DIR/build" -DCMAKE_BUILD_TYPE=Release "${CONFIGURE[@]}" \
    > "$AVALON_DIR/build-configure.log" 2>&1 || { tail -20 "$AVALON_DIR/build-configure.log"; fail "cmake failed (log: $AVALON_DIR/build-configure.log)"; }
cmake --build "$AVALON_DIR/build" -j"$JOBS" --target llama-server > "$AVALON_DIR/build.log" 2>&1 \
    || { tail -30 "$AVALON_DIR/build.log"; fail "build failed (log: $AVALON_DIR/build.log)"; }
SERVER=$AVALON_DIR/build/bin/llama-server
echo "built $SERVER"

# ---------------------------------------------------------------------------------------------------------------------
if [ "${SKIP_MODEL:-0}" != 1 ]; then
    say "Downloading $MODEL_NAME (~$MODEL_GIB GiB, resumable: run the installer again if it stops)"

    VENV=$AVALON_DIR/.venv
    [ -x "$VENV/bin/python" ] || python3 -m venv "$VENV" || fail "python3 -m venv failed (Debian / Ubuntu: apt install python3-venv)"
    "$VENV/bin/pip" install -q --upgrade "huggingface_hub>=0.34"
    EXCLUDES=(--exclude '*.jpg' --exclude '*.md')
    for f in $SKIP_FILES; do EXCLUDES+=(--exclude "$f"); done
    # Qwen4's files were named ...-IQ4K-... until January 2, 2027: the same bytes, renamed here rather than downloaded again
    if [ "$AVALON_MODEL" = qwen4 ]; then
        for f in "$MODEL_DIR"/*-Avalon-IQ4K-0000?-of-00003.gguf "$MODEL_DIR"/hc-bf16/*-Avalon-IQ4K-0000?-of-00003.gguf; do
            n=${f/-Avalon-IQ4K-/-Avalon-HQ-IQ5K-}
            if [ -L "$f" ] && [ ! -e "$f" ]; then rm "$f"; elif [ -e "$f" ] && [ ! -e "$n" ]; then mv "$f" "$n"; fi
        done
        [ ! -f "$MODEL_DIR/.avalon-verified" ] || sed -i 's/-Avalon-IQ4K-/-Avalon-HQ-IQ5K-/' "$MODEL_DIR/.avalon-verified"
    fi
    "$VENV/bin/hf" download "$HF_REPO" --local-dir "$MODEL_DIR" "${EXCLUDES[@]}"

    say "Verifying the SHA-256 of every file"
    "$VENV/bin/python" - "$HF_REPO" "$MODEL_DIR" "$SKIP_FILES" <<'EOF'
import hashlib, json, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
repo, root, skip = sys.argv[1], sys.argv[2], set(sys.argv[3].split())
tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true"))
files = [(f["path"], f["lfs"]["oid"], f["size"]) for f in tree
         if f["type"] == "file" and f.get("lfs") and not f["path"].endswith(".jpg") and f["path"] not in skip]
done_path = os.path.join(root, ".avalon-verified")
done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
def check(item):
    path, oid, size = item
    p = os.path.join(root, path)
    if not os.path.exists(p) or os.path.getsize(p) != size:
        return path, "missing or incomplete"
    key = f"{path}:{oid}:{int(os.path.getmtime(p))}"
    if key in done:
        return path, key
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(16 << 20):
            h.update(b)
    return path, key if h.hexdigest() == oid else "SHA-256 mismatch"
bad = []
with ThreadPoolExecutor(max(1, min(8, os.cpu_count() or 1))) as ex:
    for path, r in ex.map(check, files):
        if ":" in r:
            done.add(r)
        else:
            bad.append(path); print(f"  {path}: {r}")
open(done_path, "w").write("\n".join(sorted(done)) + "\n")
if bad:
    for path in bad:
        try: os.remove(os.path.join(root, path))
        except FileNotFoundError: pass
    sys.exit(f"{len(bad)} file(s) removed: run the installer again to download them")
print(f"  {len(files)} files OK")
EOF

    # one file of another repository, verified against its SHA-256 there
    get_one() {   # REPO FILE
        "$VENV/bin/hf" download "$1" "$2" --local-dir "$MODEL_DIR"
        "$VENV/bin/python" - "$1" "$MODEL_DIR" "$2" <<'EOF'
import hashlib, json, os, sys, urllib.request
repo, root, name = sys.argv[1], sys.argv[2], sys.argv[3]
tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true"))
oid = next(f["lfs"]["oid"] for f in tree if f["path"] == name)
h = hashlib.sha256()
with open(os.path.join(root, name), "rb") as f:
    while b := f.read(16 << 20):
        h.update(b)
if h.hexdigest() != oid:
    os.remove(os.path.join(root, name))
    sys.exit(f"{name}: SHA-256 mismatch, removed: run the installer again to download it")
print(f"  {name} OK")
EOF
    }

    # the BF16 hyper-connection shards (AVALON_HC_BF16=1) load with the shared shard 3 from their own directory
    if [ "$AVALON_MODEL" = qwen4 ] && [ "${AVALON_HC_BF16:-0}" = 1 ]; then
        ln -sf ../Qwen4-35B-A3B-Avalon-HQ-IQ5K-00003-of-00003.gguf "$MODEL_DIR/hc-bf16/"
        echo "hyper-connection FFN weights: BF16 (hc-bf16/)"
    fi
    for f in $SKIP_FILES; do
        case "$f" in *HQ-IQ5K-0000[12]-of-00003.gguf)
            [ -f "$MODEL_DIR/$f" ] && warn "$MODEL_DIR/$f is no longer used (the other hyper-connection variant): delete it to free ~11 GB" ;;
        esac
    done

    if [ -n "$MTP_REPO" ]; then
        say "Downloading the draft ($MTP_REPO, $MTP_GGUF)"
        get_one "$MTP_REPO" "$MTP_GGUF"
    fi

    if [ -n "$MMPROJ" ] && [ "${SKIP_VISION:-0}" != 1 ]; then
        say "Downloading the vision projector ($MMPROJ_REPO, $MMPROJ, for images; SKIP_VISION=1 skips it)"
        get_one "$MMPROJ_REPO" "$MMPROJ"
    fi

    if [ -n "$LORA" ] && [ "${SKIP_LANGFIX:-0}" != 1 ]; then
        say "Downloading the language-fix LoRA ($LORA_REPO, $LORA, used with AVALON_LANGFIX=1; SKIP_LANGFIX=1 skips it)"
        get_one "$LORA_REPO" "$LORA"
    fi
fi

# ---------------------------------------------------------------------------------------------------------------------
# HRX (the default on RDNA3 / RDNA4, AVALON_HRX=0: not): AMD's experimental HIP runtime (github.com/ROCm/hrx-system, Apache 2.0 with LLVM exceptions,
# licenses/LICENSE-hrx; not an official ROCm component) in place of ROCm's libamdhip64.so.7, preloaded by the launcher. Our
# build of the branch avalon-1222 of github.com/freriadoc/hrx-system (HRX upstream 681bc01380, the prompt ring's copies on
# the SDMA engine, on a queue of their own, and the graph pull requests ROCm/hrx-system#3864 and #3865, not merged upstream),
# made in manylinux_2_28 (glibc 2.27 or later). RX 7900 XT, 2.0.0: generation
# +10 % with Qwen4-35B-A3B, +3 to +5 % with Glimmer, +3 to +7 % with Qwen3.8 (equal with MTP from 131k), prompts -1 to -4 %. Measured on a gfx1100 only. The DFlash2
# GPU drafter (LLAMA_DFLASH_PACK) is off under it
HRX_TAG=hrx-avalon-1222
HRX_SHA256=05012bf99c5ee1eaaef54c622e2cc62289d7356d24778efb3ec27a0a8ccef903
HRX_LIB=${XDG_DATA_HOME:-$HOME/.local/share}/avalon/hrx/$HRX_TAG/libamdhip64.so.7
HRX_DEFAULT=0
if [ "${AVALON_HRX:-0}" = 1 ] && [ "$BACKEND" = cuda ]; then warn "AVALON_HRX is for AMD cards: ignored"; AVALON_HRX=0; fi
if [ "${AVALON_HRX:-0}" = 1 ]; then
    say "Downloading the HRX runtime ($REPO_URL/releases/tag/$HRX_TAG)"
    mkdir -p "$(dirname "$HRX_LIB")"
    if curl -fsSL -o "$HRX_LIB.part" "$REPO_URL/releases/download/$HRX_TAG/libamdhip64.so.7" &&
            echo "$HRX_SHA256  $HRX_LIB.part" | sha256sum -c --quiet -; then
        mv "$HRX_LIB.part" "$HRX_LIB"
        HRX_DEFAULT=1
    else
        rm -f "$HRX_LIB.part"
        msg="HRX: the download or its SHA-256 check failed; the launcher keeps ROCm's runtime"
        if [ "${HRX_ASKED:-}" = 1 ]; then fail "$msg"; else warn "$msg"; fi
    fi
    [ "$AMDGPU_TARGETS" = gfx1100 ] || warn "HRX is measured on a gfx1100 only (GPU $AMDGPU_TARGETS)"
fi

# ---------------------------------------------------------------------------------------------------------------------
# Kernel memory settings. The experts fill most of the RAM and are registered with the GPU driver (KFD) without being
# pinned: when the kernel moves one of those pages (compaction), the driver stops every GPU queue of the server until
# it has remapped it (steps of 0.5 - 2.5 s). No proactive compaction, no burst of reclaim and compaction after each
# fragmentation event (watermark boost), kswapd woken a little earlier (a prompt's allocations no longer reclaim in the
# server's own thread), and compaction leaves the pages the server mlocks (its experts) where they are. System-wide,
# once: AVALON_TUNE=1 writes them with sudo.
SYSCTL_FILE=/etc/sysctl.d/99-avalon-mem.conf
SYSCTLS="vm.compaction_proactiveness = 0
vm.watermark_boost_factor = 0
vm.watermark_scale_factor = 30
vm.compact_unevictable_allowed = 0"
tune_needed=0
[ "$BACKEND" = cuda ] || while read -r key _ val; do
    [ "$(sysctl -n "$key" 2>/dev/null)" = "$val" ] || tune_needed=1
done <<< "$SYSCTLS"
if [ $tune_needed = 1 ]; then
    if [ "${AVALON_TUNE:-0}" = 1 ]; then
        say "Writing the kernel memory settings to $SYSCTL_FILE (sudo)"
        printf '%s\n' "$SYSCTLS" | sudo tee "$SYSCTL_FILE" >/dev/null && sudo sysctl -q -p "$SYSCTL_FILE"
    else
        warn "recommended kernel memory settings not set (GPU stalls when the kernel compacts memory):
$SYSCTLS
  run the installer again with AVALON_TUNE=1 to write them to $SYSCTL_FILE (sudo, once)"
    fi
fi
# the server mlocks its experts (most of the RAM): beyond the memlock limit they are left unlocked, and compaction can
# move them again
if [ "$(ulimit -l)" != unlimited ]; then
    warn "the memlock limit is $(ulimit -l) KiB: the server cannot lock its experts in RAM (GPU stalls when the kernel
  compacts memory). To lift it: echo '$USER - memlock unlimited' | sudo tee /etc/security/limits.d/99-avalon-memlock.conf
  then log in again"
fi

# ---------------------------------------------------------------------------------------------------------------------
LAUNCHER=avalon-server-$AVALON_MODEL
VISION_LINE=
[ -n "$MMPROJ" ] && VISION_LINE="[ -f $MMPROJ ] && VISION=(--mmproj $MMPROJ --no-mmproj-offload)"
LANGFIX_DOC=; LANGFIX_LINES=
if [ -n "$LORA" ]; then
    LANGFIX_DOC="# AVALON_LANGFIX=1 (or a strength, e.g. 0.5): LPFchan's language-fix LoRA (no drift into Chinese characters in other
# languages; perplexity +0.9 % on Strata's quality set); off by default"
    LANGFIX_LINES="case \"\${AVALON_LANGFIX:-0}\" in
    0|'') ;;
    *) [ -f $LORA ] || { echo \"AVALON_LANGFIX: no $MODEL_DIR/$LORA (run the installer without SKIP_LANGFIX)\" >&2; exit 1; }
       if [ \"\$AVALON_LANGFIX\" = 1 ]; then LANGFIX=(--lora $LORA); else LANGFIX=(--lora-scaled $LORA:\$AVALON_LANGFIX); fi
       echo \"language-fix LoRA: \$AVALON_LANGFIX\" >&2 ;;
esac"
fi
say "Installing the launcher $BIN_DIR/$LAUNCHER (and avalon-server, the model installed last)"

mkdir -p "$BIN_DIR"
{
cat <<EOF
#!/usr/bin/env bash
# Avalon: $MODEL_NAME with its draft, $CONTEXT context, OpenAI-compatible API on http://\${HOST:-127.0.0.1}:\${PORT:-8080}
# Extra arguments go to llama-server (e.g. -c 65536 for a smaller context).
EOF
[ $VOCAB_LIST = 0 ] || echo "# AVALON_DRAFT_VOCAB=auto|en-fr|cjk|latin|fr|cyrillic|arabic|en|full: the MTP draft's vocabulary (installed: $AVALON_DRAFT_VOCAB)"
[ -z "$LANGFIX_DOC" ] || printf '%s\n' "$LANGFIX_DOC"
[ "$BACKEND" = cuda ] || cat <<EOF
# AVALON_HRX=1|0: AMD's experimental HRX runtime in place of ROCm's (installed: $HRX_DEFAULT; the installer with AVALON_HRX=1
# downloads it)
EOF
echo 'DRAFT_VOCAB=()'
if [ $VOCAB_LIST = 1 ]; then
declare -f draft_vocab_script draft_vocab_auto
cat <<EOF
VOCAB=\${AVALON_DRAFT_VOCAB:-$AVALON_DRAFT_VOCAB}
[ "\$VOCAB" = auto ] && VOCAB=\$(draft_vocab_auto)
if [ "\$VOCAB" != full ]; then
    [ -f "$AVALON_DIR/data/draft-vocab/\$VOCAB.bin" ] || { echo "AVALON_DRAFT_VOCAB=\$VOCAB: no $AVALON_DIR/data/draft-vocab/\$VOCAB.bin" >&2; exit 1; }
    DRAFT_VOCAB=(--spec-draft-vocab "$AVALON_DIR/data/draft-vocab/\$VOCAB.bin")
fi
echo "MTP draft vocabulary: \$VOCAB" >&2
EOF
fi
cat <<EOF
# Images: the vision projector when it is there, its encoder on the CPU (its VRAM stays with the expert cache)
cd "$MODEL_DIR"
$ENVS
VISION=()
$VISION_LINE
LANGFIX=()
$LANGFIX_LINES
if [ "\${AVALON_HRX:-$HRX_DEFAULT}" = 1 ]; then
    [ -f "$HRX_LIB" ] || { echo "AVALON_HRX=1: no $HRX_LIB (run the installer with AVALON_HRX=1)" >&2; exit 1; }
    export LD_PRELOAD="$HRX_LIB\${LD_PRELOAD:+:\$LD_PRELOAD}"
    echo "runtime: HRX ($HRX_LIB)" >&2
fi
# the server in a scope that never swaps (no root): the kernel leaves the experts and the GPU's host buffers in place
# and takes the page cache and other programs' idle memory instead; without systemd, started as it is
RUN=()
systemd-run --user --scope -q -p MemorySwapMax=0 true 2>/dev/null && RUN=(systemd-run --user --scope -q -p MemorySwapMax=0)
exec "\${RUN[@]}" "$SERVER" -m $MAIN_GGUF \\
  $ARGS \\
  -md $MTP_GGUF $SPEC "\${DRAFT_VOCAB[@]}" \\
  $DRAFT_ARGS "\${VISION[@]}" "\${LANGFIX[@]}" \\
  --host "\${HOST:-127.0.0.1}" --port "\${PORT:-8080}" "\$@"
EOF
} > "$BIN_DIR/$LAUNCHER"
chmod +x "$BIN_DIR/$LAUNCHER"
ln -sf "$LAUNCHER" "$BIN_DIR/avalon-server"
case ":$PATH:" in *":$BIN_DIR:"*) ;; *) warn "$BIN_DIR is not in your PATH" ;; esac

say "Done. Start it with: avalon-server   (or $LAUNCHER; then open http://127.0.0.1:8080)"
