# Issue: v0 data recipe and proxy training (parked 2026-11-29)

**Status: parked.** On 2026-11-29 the owner moved focus to the zoo UI for researchers. Data work for the recipe is done
(zoo `a99a340`); nothing below has been trained or downloaded. Pick this up from here; every number below comes from
`zoo/registry.db` at that commit and is re-queryable with the SQL shown.

Related: goal and arena in [`DS_SCALE_PLAN.md`](DS_SCALE_PLAN.md) section 6 (do not re-decide them), conveyor in
[`PIPELINE.md`](PIPELINE.md), gaps checklist in [`../zoo/docs/PLAN_V0_RECIPE.md`](../zoo/docs/PLAN_V0_RECIPE.md).

## 1. Goal (fixed)
Beat Dolma 3 (OLMo 3) and SmolLM3 pretraining data at equal proxy budget, fully open (weights, licence, data, code).
Equal budget = same architecture, tokenizer, token count, schedule and seeds; only the data differs.
Win = our mix beats both on the OLMES macro average outside seed noise, with no loss beyond noise on code.

## 2. What is in zoo now
| What | Where in registry.db | Notes |
|---|---|---|
| Dolma 3 Mix (6T, Olmo-3-7B) | `datasets.id=196`, `dataset_components.parent_id=196` | shares below |
| SmolLM3 stage mixes | ids 417 (stage 1, 8T), 418 (stage 2, 2T), 419 (stage 3 decay, 1.1T), 420/421 (long context, 50B each), 422 (mid-training) | from `HuggingFaceTB/smollm3-configs` yaml + blog; source per component in `note`; file `zoo/data/oss_research/smollm3_stages.json` |
| Data-ablation results | `dataset_quality_evals` (1,311 rows, 10 papers) | comparable **only within one setup** (`paper` + `setup_ref`) |
| DataDecide | 25 recipes × 150M (14.7B tok) and 1B (100B tok), OLMES-10 macro and per task | only 150M and 1B imported; the other sizes (4M-750M, incl. 60M) are not |
| Pipeline steps | `pipeline_steps` (764 rows from cards and papers) | filter/dedup settings per dataset |
| Licences, data dates, domains | `datasets.license_raw`, `data_from`, `data_to`, `domain` | hand-reviewed for the ~30 main corpora (`zoo/seeds/dataset_fixes.csv`, source per row) |
| Paper claims (ideas graph) | `#/ideas` in the catalogue | data-curation papers labelled 2026-11-29: DCLM, DataDecide, Nemotron-CC, SmolLM2, Olmo 3, FineWeb2, MegaMath, Common Pile (+ FineWeb earlier) |

## 3. Targets side by side
```sql
select c.name, round(c.share_pct,2), d.license_raw, d.data_to
from dataset_components c left join datasets d on d.id=c.child_id where parent_id in (196,417) order by parent_id, share_pct desc;
```
| Slice | Dolma 3 Mix (196) | SmolLM3 stage 1 (417) | SmolLM3 stage 3 decay (419) |
|---|---|---|---|
| Web | common_crawl 76.1% | DCLM-Baseline 37.0%, FineWeb-Edu 33.3%, FineWeb2 (multilingual) 12.0% | DCLM 29.8, FineWeb-Edu 19.9, FineWeb2 12.3 |
| Science / PDF | olmocr_science_pdfs 13.6% | peS2o 2.0% | |
| Code | stack_edu 6.9% | Stack-Edu 11.0% + StarCoder2 PRs/Jupyter/issues/Kaggle ~1.5% | Stack-Edu 21.1 |
| Math | finemath-3plus 2.6%, proof-pile arxiv 0.9% | FineMath 3+ 1.7%, InfiWebMath 3+ 1.0% | math 9.3 |
| Other | wiki 0.04% | StackExchange 0.4%, Wikipedia 0.1% | other 7.6 |

Missing in zoo (no dataset row): Wikipedia (en + multilingual), StackExchange, OpenMathInstruct-2, TinyGSM-MIND,
Dolmino math synth, the long-context SFT sets, the Llama-Nemotron subset. Add them only if the recipe uses them.

## 4. Evidence so far (within-paper only)
DataDecide, OLMES-10 macro average (`benchmark like 'OLMES%'`, averaged over seeds):

| Recipe | 150M rank (score) | 1B rank (score) |
|---|---|---|
| DCLM-Baseline (QC FW 3%) | 1 (46.41) | 9 (54.45) |
| DCLM-Baseline (QC 7%, FW3) | 2 (46.38) | - |
| DCLM-Baseline (QC 20%) | 4 (45.86) | 2 (59.05) |
| DCLM-Baseline (QC 7%, FW2) | 5 (45.64) | 3 (58.97) |
| Falcon+CC (QC Orig 10%) | 6 (44.96) | 1 (59.28) |
| Dolma 1.7 | bottom (39.78) | bottom group (53.45) |

Takeaways:
1. A quality-filtered DCLM-style web base wins at both sizes; Dolma 1.x mixes are last. That is the v0 web base.
2. **The strictest filter (top 3%) wins at 150M and drops to 9th at 1B.** Filter strictness does not transfer across
   scale. This is the main risk for our proxy plan: decisions about filter thresholds made at 60M/150M may be wrong at 1B.
   DataDecide recommends likelihood (not accuracy) metrics for prediction; check whether the flip persists in those.
3. Cross-paper comparisons (e.g. DataDecide 150M vs DCLM 1.4B tables) are "untested" in the recipe, never a ranking.

## 5. v0 recipe draft (to write up as `mop/RECIPE_V0.md`)
A starting point for proxies, not a claim that it wins. Shares to be set by ablations; first guess = SmolLM3 stage 1
shape (web-heavy), since Dolma 3's 76% raw CC is the weaker web choice by DataDecide.

| Slice | Candidate | Licence (zoo) | Data to | Why | Open question |
|---|---|---|---|---|---|
| Web base | DCLM-Baseline with a QC filter at 10-20% | cc-by-4.0 | 2022 | top 3 at both 150M and 1B | data ends 2022: need a fresh CC slice from our conveyor |
| Web edu | FineWeb-Edu | odc-by | 2025-06 | SmolLM3 33%; FineWeb paper tables | overlap with DCLM (both CC): dedup across them |
| Web ours | conveyor output on recent CC (dclm_plus config) | ours (CC ToU) | 2026 | the novel part: freshness + our filters | edu classifier weak (F1 0.57), LLM-text detector unusable; see DS_SCALE_PLAN slice findings |
| Multilingual | FineWeb2 | odc-by | 2024-04 | SmolLM3 12% | needed at all for an English proxy? probably drop at 60M/150M |
| Code | Stack-Edu (+ StarCoder2 PRs/issues/notebooks) | per-file permissive | 2023-09 | both rivals use it | |
| Math | FineMath 3+, MegaMath, InfiWebMath 3+ | odc-by (FineMath); MegaMath: check | | MegaMath paper Table 21 (1.1B, 55B tok) | small share at proxy scale, invisible on OLMES; skip at 60M? |
| Science | peS2o or olmOCR science PDFs | odc-by / check | | Dolma 3 bets 13.6% on PDFs | PDF long-docs via VLM OCR is one of our win attempts |

Filter and dedup settings come from `pipeline_steps` and the labelled claims. Where papers disagree (example already
in the ideas graph: global dedup across snapshots (DeepSeek LLM) vs per-snapshot dedup (FineWeb)), it becomes an
ablation, not a choice.

## 6. Tasks
### T1. Write `mop/RECIPE_V0.md` (no compute, ~1 session)
- [ ] Tables of section 3 and 5 with final candidate per slice, share, licence, data date, zoo id.
- [ ] Drop anything not open by our bar (true OSS: data licence must allow redistribution of a derived mix).
- [ ] Filter/dedup settings per slice with their `pipeline_steps` source rows.
- [ ] List of contested claims from `#/ideas` (filter "Papers disagree", data-curation papers), each with the
      ablation that would settle it and how much it could move the mix.
- [ ] Import the DataDecide sizes below 150M (60M at least) into `dataset_quality_evals`; free, they are in
      `allenai/DataDecide-eval-results`. Needed because 60M is our cheapest proxy.

### T2. Validate the trainer (GPU, owner go needed)
- [ ] Reproduce one DataDecide 60M run (same corpus, e.g. DCLM-Baseline sample, OLMo arch, OLMo tokenizer, their LR,
      batch and token budget). Match published loss and OLMES within seed noise. Until this passes no comparison counts.
- [ ] Cost: 60M × ~6B tokens ≈ 2e18 FLOPs ≈ ~9 h on the 4090.

### T3. Train the rival baselines
- [ ] "Dolma 3 Mix" sample and "SmolLM3 stage-1" sample at the same token count and published proportions
      (sections 3 shares). 3 seeds at 60M.
- [ ] Data: sample from the public HF releases (no conveyor needed); ≈ 6B tokens each, ~25 GB tokenized each: too big
      for the Mac's free disk, so `~/backups/loppylab` (bulk data location) or the GPU box.

### T4. Our v0 mix and the ablations
- [ ] v0 mix (section 5) at 60M, 3 seeds.
- [ ] Ablations in priority order (from DS_SCALE_PLAN "where we try to win" + claims): QC threshold (10 vs 20%, given
      the 150M→1B flip); global vs per-snapshot dedup; LLM-text filter once a modern detector exists; rewriting
      mid-quality buckets; code mix (commits/diffs, repo-ordered); best-member dedup; mixture search.
- [ ] Program: ~10 recipes × 3 seeds × 60M (~11 GPU-days) + 3-4 finalists × 150M (~2.5 days each, ~10 GPU-days).

### T5. Data volume for our CC slice
- [ ] ~10B web tokens for a 15B-token 150M run ≈ 4,000 WARC pieces ≈ 4-5 TB download (measured: 590 MB WARC → 2.39M
      tokens). Needs a fast link and ~15 TB scratch; not the Mac, not on mobile data.

## 7. Owner decisions blocking this issue
1. GPU: the 4090 is on `ryzen`, which agents may not wake. Allow it for T2-T4, or name another box.
2. Download box and disk for T5 (4-5 TB in, ~15 TB scratch).
3. Whether multilingual (FineWeb2) and math are in v0 at proxy scale or deferred (they barely show on OLMES).
4. LLM labelling budget for classifiers (DS_SCALE_PLAN: 100k docs ≈ $19, ~28 h at the rate limit), inside the
   $30/week OpenCode Go cap.

## 8. Risks
- Rank flips between proxy and target scale (section 4, point 2). Mitigation: likelihood metrics, 2 proxy sizes, and
  treating threshold choices as low-confidence.
- Seed noise larger than the effect: use DataDecide's published seed spread as the noise bar.
- Freshness: DCLM ends 2022, Stack-Edu 2023-09; 2026 CC is ~44% LLM-looking pages (label pilot). Fresh data may hurt
  before the LLM-text filter exists.
- Licence drift: Dolma 3 components (olmOCR PDFs) and MegaMath licences are not yet confirmed in zoo.

## 9. Done when
`RECIPE_V0.md` written (T1), trainer reproduces DataDecide 60M within noise (T2), both rival baselines and v0 trained
at 60M × 3 seeds with results and manifests published (T3-T4), and the comparison is in zoo `dataset_quality_evals`
as our own setup, shown on `#/dcompare`.
