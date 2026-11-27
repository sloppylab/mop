#!/usr/bin/env python3
"""decon v2 reference builder.  Run from conveyor/:  python3 -I decon/build_decon_v2.py
Reads decon/documents/*.jsonl.zst (v1 Dolma reference, one concatenated text per item) and writes
decon/bff_input_v2/<bench>.jsonl.gz (cleaned reference, same Dolma-ish format) + decon/v2_stats.json.

Steps: (1) per-bench field policy (POLICY below), (2) paragraph-level cleaning rules:
  R1 drop paragraphs with a 'trace' look (json/diff/code-fence-only lines) in head-mode benches (inside extractor),
  R2 drop a paragraph (>=13 bff tokens) that occurs in >=3 different benchmarks,
  R3 drop a paragraph that is repeated in >=20 items of the same bench (templates / system prompts),
  R4 drop a paragraph where >=50% of its 13-grams occur in >=2 documents of the web corpus (boilerplate),
  R5 drop paragraphs > 6000 chars (literal test-input blobs),
  R7 collapse runs of >=4 identical punctuation chars/tokens to 3 (squash()),
  R6 drop low-information paragraphs: < 4 alphabetic tokens (so pure number/punctuation runs go) or < 5 distinct tokens (separator lines, '- - - -', '1 2 3 ... 16', '?????').
The tokenizer used for R2-R4 is a regex approximation of bff's unicode split_word_bounds tokenizer
(whitespace dropped, punctuation kept as tokens, case kept); bff itself is used for the final filter."""
import glob, gzip, json, os, re, sys
from collections import defaultdict
from compression import zstd

ROOT = os.getcwd()
DOCS = f'{ROOT}/decon/documents'
OUT = f'{ROOT}/decon/bff_input_v2'
WEB = glob.glob(f'{ROOT}/data/dolma/cc_raw/documents/*.jsonl.zst')
N = 13
WEB_FRAC = 0.5      # R4 threshold
WEB_MIN_DOCS = 2
XBENCH_MAX = 3      # R2: drop if in >= this many benches
REPEAT_MAX = 20     # R3
CAP = 6000          # R5

TOK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]|\w+(?:['’.]\w+)*|[^\w\s]")
def toks(s): return TOK.findall(s)
def ngram_hashes(tk):
    return [hash(' '.join(tk[i:i + N])) for i in range(len(tk) - N + 1)]
def normkey(tk): return hash(' '.join(t.lower() for t in tk if re.match(r'\w', t)))

# ---------------- per-benchmark field policy ----------------
# full      : whole item text (question + options/context + answer / code + tests); items are Q/A-shaped already
# head:K:C  : agentic / long-trace benches: only the task statement = first K prose paragraphs (>=13 tokens, not json/diff/code),
#             starting after the first 'user'/'human' role line when the item is a chat transcript, capped at C chars
# zjson     : item is a JSON chat array (zclawbench): decode the first user message, then head:3:1500
# skip      : nothing identifiable as task text (state dumps / ids / numbers)
POLICY = {}
for b in """gpqa_diamond mmlu mmlu_pro arc_easy arc_challenge hellaswag piqa winogrande boolq openbookqa commonsenseqa siqa gsm8k math_500 math_full
aime_2024 aime_2025 aime_2026 humaneval mbpp mbpp_plus bbh drop triviaqa nq_open squad squad_v2 cruxeval ds1000 multipl_e ifeval
ai_for_good_lab_global_mmlu_lite allenai_ifbench_test cais_wmdp joschka_wmdp codelion_simpleqa_verified google_simpleqa_verified google_deepsearchqa
joschka_big_bench_hard eleutherai_drop matharena_aime_2026 matharena_hmmt_feb_2026 maxwell_jia_aime_2024 sapiens_technology_simple_bench mmmu_mmmu
mme_benchmarks_video_mme_v2 ikala_tmmluplus vals_ai_finance_agent wis_k_instruction_following_eval vclab_polyu_omnicompass unipatai_babyvision
joelniklaus_lexam_hard scaleai_scipredict oitaaa_gdp_pdf lthn_livebench tonychenxyz_livecodebench finzdata_forecast_bench gsma_leaderboard
qwen_recreationbench likaixin_screenspot_pro eit_nlp_mmau minimaxai_vibe""".split():
    POLICY[b] = ('full',)
POLICY['humaneval_plus'] = ('skip', 'prompt/solution identical to humaneval; remainder is 66 KB/item of literal test-input lists')
POLICY['meta_agents_research_environments_gaia2'] = ('skip', 'item = truncated JSON scenario state (100 KB), no separable task text')
POLICY['zai_org_zclawbench'] = ('zjson',)
POLICY['swebench_verified'] = ('head', 12, 5000)      # problem_statement (patch/tests are diff lines, excluded by prose filter)
POLICY['harborframework_terminal_bench_2_0'] = ('head', 3, 1500)
# everything else in documents/ is an agentic / long-document / multi-field registry bench -> task statement only
DEFAULT_HEAD = ('head', 3, 1500)

ROLE = {'system', 'user', 'human', 'assistant', 'gpt', 'tool', 'observation', 'function_call'}
NONPROSE = ('{', '[', 'diff ', 'index ', '--- ', '+++ ', '@@', '+', '-', ' ', '\t', '<|', '```', '<!--', '#!', 'import ', 'from ', 'def ', 'class ')
def is_prose(p, tk=None):
    if p.startswith(NONPROSE): return False
    tk = tk if tk is not None else toks(p)
    if len(tk) < N: return False
    alpha = sum(1 for t in tk if t[0].isalpha())
    return alpha / len(tk) >= 0.5

def head_paras(text, K, C):
    lines = [l.rstrip('\r') for l in text.split('\n')]
    start = 0
    if lines and lines[0].strip() in ROLE:           # chat transcript: start after the first user/human turn
        for i, l in enumerate(lines):
            if l.strip() in ('user', 'human'): start = i + 1; break
    out, n = [], 0
    for l in lines[start:]:
        if not l.strip(): continue
        if is_prose(l):
            out.append(l); n += len(l)
            if len(out) >= K or n >= C: break
    return out

ZRE = re.compile(r'"role": "user", "content": (?:\[\{"type": "text", "text": )?"((?:[^"\\]|\\.)*)"')
def item_paras(bench, text):
    pol = POLICY.get(bench, DEFAULT_HEAD)
    k = pol[0]
    if k == 'skip': return []
    if k == 'full':
        return [l.rstrip('\r') for l in text.split('\n') if l.strip() and len(l) <= CAP]
    if k == 'zjson':
        m = ZRE.search(text)
        if not m: return []
        try: t = json.loads('"' + m.group(1) + '"')
        except Exception: return []
        return head_paras(t, 3, 1500)
    return head_paras(text, pol[1], pol[2])

# derivative copies of the same underlying eval collapse to one family for R2 (otherwise MMLU / MMLU-Pro / Global-MMLU-Lite etc.
# would delete each other's genuine items). Anything not listed is its own family.
FAM = {}
for fam, bs in {'mmlu': 'mmlu mmlu_pro ai_for_good_lab_global_mmlu_lite', 'mbpp': 'mbpp mbpp_plus multipl_e humaneval humaneval_plus',
                'drop': 'drop eleutherai_drop', 'bbh': 'bbh joschka_big_bench_hard', 'wmdp': 'cais_wmdp joschka_wmdp',
                'aime': 'aime_2024 maxwell_jia_aime_2024 aime_2025 aime_2026 matharena_aime_2026', 'simpleqa': 'codelion_simpleqa_verified google_simpleqa_verified',
                'math': 'math_500 math_full', 'ifeval': 'ifeval wis_k_instruction_following_eval allenai_ifbench_test',
                'tb': 'harborframework_terminal_bench harborframework_terminal_bench_2_0 harborframework_terminal_bench_2_1 harborframework_terminal_bench_science',
                'swe': 'swebench_verified swe_bench_swe_bench_multilingual swe_bench_swe_bench_multimodal scaleai_swe_bench_pro',
                'sq': 'squad squad_v2', 'tc': 'tencent_cl_bench tencent_cl_bench_life', 'skills': 'benchflow_skillsbench',
                'claw': 'claw_eval_claw_eval internlm_wildclawbench zai_org_zclawbench'}.items():
    for b in bs.split(): FAM[b] = fam
# R3 (same-bench repeats) only where a template/system prompt can repeat; never for passage-sharing Q/A benches (squad, drop, mmlu ...)
R3_BENCHES = {'tonychenxyz_livecodebench', 'lthn_livebench', 'eit_nlp_mmau', 'ai_for_good_lab_global_mmlu_lite'}
def r3_applies(b): return POLICY.get(b, DEFAULT_HEAD)[0] in ('head', 'zjson') or b in R3_BENCHES

RUN_CH = re.compile(r'([^\w\s])\1{3,}')                 # ----------  ->  ---
RUN_TK = re.compile(r'(\S+)(?:\s+\1){3,}')                # 0 0 0 0 0  ->  0 0 0   (also '- - - - -')
def squash(p):
    """R7: collapse runs of >=4 identical punctuation chars / identical tokens to 3, so the reference holds no 13-gram that is just a
    separator line, table rule or repeated filler (such n-grams otherwise match every web page with a ruler)."""
    return RUN_TK.sub(lambda m: ' '.join([m.group(1)] * 3), RUN_CH.sub(lambda m: m.group(1) * 3, p))

def read(f):
    for l in zstd.open(f, 'rt'):
        yield json.loads(l)

def main():
    os.makedirs(OUT, exist_ok=True)
    # --- web corpus: 13-gram -> number of docs (only keep those seen in >=2 docs) ---
    seen, common = set(), set()
    ndocs = 0
    for f in WEB:
        for d in read(f):
            ndocs += 1
            hs = set()
            for p in d['text'].split('\n'):
                tk = toks(p)
                if len(tk) >= N: hs.update(ngram_hashes(tk))
            for h in hs:
                if h in seen: common.add(h)
                else: seen.add(h)
    print('web docs', ndocs, 'distinct 13-grams', len(seen), 'in>=2 docs', len(common), flush=True)
    del seen

    # --- pass 1: extract paragraphs per bench ---
    items = {}                                   # bench -> list of (id, [paras])
    xb = defaultdict(set)                        # normkey -> benches
    rep = defaultdict(lambda: defaultdict(int))  # bench -> normkey -> item count
    stats = {}
    for f in sorted(glob.glob(f'{DOCS}/*.jsonl.zst')):
        b = os.path.basename(f)[:-len('.jsonl.zst')]
        lst = []
        for d in read(f):
            ps = item_paras(b, d['text'])
            seen_here = set()
            for p in ps:
                tk = toks(p)
                if len(tk) >= N:
                    k = normkey(tk); xb[k].add(FAM.get(b, b))
                    if k not in seen_here: rep[b][k] += 1; seen_here.add(k)
            lst.append((d['id'], ps))
        items[b] = lst
        stats[b] = {'policy': list(POLICY.get(b, DEFAULT_HEAD)), 'items': len(lst)}
    # --- pass 2: apply R2-R4, write ---
    dropped_examples = defaultdict(list)
    for b, lst in items.items():
        s = stats[b]; s.update(paras_in=0, paras_flaggable_in=0, drop_xbench=0, drop_repeat=0, drop_web=0, drop_lowinfo=0, paras_out=0, flaggable_out=0, items_out=0, chars_out=0)
        with gzip.open(f'{OUT}/{b}.jsonl.gz', 'wt') as w:
            for iid, ps in lst:
                keep = []
                for p in ps:
                    tk = toks(p)
                    s['paras_in'] += 1
                    if len(tk) < N: keep.append(squash(p)); continue       # short: invisible to bff (min-ngram-size 13), kept for fidelity
                    s['paras_flaggable_in'] += 1
                    k = normkey(tk)
                    reason = None
                    wt = [t.lower() for t in tk if t[0].isalpha()]
                    if len(wt) < 4 or len(set(tk)) < 5: reason = 'lowinfo'
                    elif len(xb[k]) >= XBENCH_MAX: reason = 'xbench'
                    elif r3_applies(b) and rep[b][k] >= REPEAT_MAX: reason = 'repeat'
                    else:
                        hs = ngram_hashes(tk)
                        if sum(1 for h in hs if h in common) / len(hs) >= WEB_FRAC: reason = 'web'
                    if reason:
                        s['drop_' + reason] = s.get('drop_' + reason, 0) + 1
                        if sum(1 for x in dropped_examples[reason] if x[0] == b) < 3: dropped_examples[reason].append((b, p[:160]))
                        continue
                    keep.append(squash(p)); s['flaggable_out'] += 1
                s['paras_out'] += len(keep)
                if any(len(toks(p)) >= N for p in keep):
                    s['items_out'] += 1; txt = '\n'.join(keep)
                    # reflow copy: bff ngrams never cross a newline, so items made of short lines (MCQ options, short answers) would only
                    # match line-by-line.  Add the kept lines joined with spaces as one extra paragraph so the same item reflowed into
                    # running text (or any line layout) also matches.  Only for Q/A-shaped ('full') benches with >1 kept line.
                    if POLICY.get(b, DEFAULT_HEAD)[0] == 'full' and len(keep) > 1:
                        txt += '\n' + ' '.join(keep)[:20000]; s['reflow_items'] = s.get('reflow_items', 0) + 1
                    s['chars_out'] += len(txt)
                    w.write(json.dumps({'id': iid, 'text': txt, 'source': 'decon_v2:' + b}, ensure_ascii=False) + '\n')
    json.dump({'web_docs': ndocs, 'web_common_13grams': len(common), 'per_bench': stats,
               'dropped_examples': {k: v for k, v in dropped_examples.items()}}, open(f'{ROOT}/decon/v2_stats.json', 'w'), ensure_ascii=False, indent=1)
    tot = lambda k: sum(s[k] for s in stats.values())
    print({k: tot(k) for k in ('items', 'items_out', 'paras_flaggable_in', 'flaggable_out', 'drop_xbench', 'drop_repeat', 'drop_web', 'drop_lowinfo', 'chars_out')})

main()
