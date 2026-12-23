# Experiments

Each script runs one experiment end to end and records exactly what was run. They expect the GB10 work
dir layout (`configs/languages_tok-zh.json`) and, from experiment 2 on, the outputs of the experiment
before them. Run them from the work dir, inside tmux. The comment block at the top of each script has the
full command.

The results are in [../docs/language-mix-experiments-2026-12.pdf](../docs/language-mix-experiments-2026-12.pdf).

| # | Script | Question | Result |
|---|---|---|---|
| 1 | `2026-12-21_new_languages.sh` | How much vocabulary do Arabic + Russian, and all nine new languages, need on Prelude's data at v2's recipe? | Arabic + Russian: 262,144. Nine languages: 303,104 |
| 2 | `2026-12-21_flag_weights.sh` | What changes if the text is weighted like `flag`, the 32B model's data, instead of v2's recipe? | Big EU languages up to 13% better, small ones up to 33% worse; −5.6% on the text the model reads |
| 3 | `2026-12-22_flag_temperature.sh` | Which weighting between equal and `flag`'s works best? Adds Georgian. | t0.3 and t0.5 keep 60–80% of the gain at a smaller cost |
| 4 | `2026-12-22_merged.sh` | Experiment 1 again, on top of the t0.3 and t0.5 bases | Arabic + Russian: 262,144. Nine languages: 344,064 (t0.3), 335,872 (t0.5) |

## How they connect

```
1  new languages on Prelude ──────────────────────────────┐
2  flag weights vs v2 recipe (downloads flag's text) ──┐  │
3  in-between weightings + Georgian (reuses that text) ─┴─►4  new languages on the t0.3 / t0.5 bases
```

## Notes

- **Experiment 4 changed the EU rule.** Each EU language is compared with the base tokenizer without the
  new languages, not with v2. Otherwise the loop would undo the chosen weighting.
- **One base per machine.** Each run of experiment 4 takes one base (`BASE=t0.3` or `BASE=t0.5`).
- **Restarting.** Every script can be restarted: finished parts are skipped. `PART=` or `SETS=` runs one part.
