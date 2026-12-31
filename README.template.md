# When can we trust automated sleep staging?

**On people it has never seen, this model automates {p5[share]:.0%} of overnight sleep scoring at {p5[error]:.1%} error.** The rest goes to a human.

Sleep technicians label a night of brain, eye and muscle signals by hand, one {metrics[segment_seconds]}-second segment at a time. A model can do this too, but its average accuracy doesn't tell a lab which segments are safe to leave unchecked. This project does: the model scores a segment only when it is confident enough, and a technician reviews the rest.

![Share of segments auto-scored against error](results/automation_curve.png)

The target, set before any results, was at least {target:.0%} auto-scored with no more than {metrics[error_limit]:.0%} wrong. It was **{target_verdict}**, but narrowly:

- **Uncertainty:** with only {metrics[people]} people, the 95% range is {p5[share_ci][0]:.0%}–{p5[share_ci][1]:.0%} auto-scored and {p5[error_ci][0]:.1%}–{p5[error_ci][1]:.1%} error.
- **Easy wake helps:** leaving out the wake before and after sleep, the share falls to {m[without_padded_wake][thresholds_repicked][share]:.0%} at {m[without_padded_wake][thresholds_repicked][error]:.1%} error.
- **A looser limit saves more work:** aiming for 10% error automates {p10[share]:.0%} at {p10[error]:.1%} error.

For context, human scorers agree with the majority label [{pub[human_agreement_with_majority]:.1%} of the time](https://pubmed.ncbi.nlm.nih.gov/23319910/), so some of the "errors" here are really disagreements between scorers.

> This is a research demo, not a medical device.

## Where not to trust it

![Error by stage, age group, stage change and person](results/error_analysis.png)

- **Light sleep (N1):** the model usually leaves N1 to a human. When it does auto-score a true N1 segment, it is wrong {e[stage][N1][auto_error]:.0%} of the time, which affects {m[n1_auto_scored_wrongly]:.0%} of all N1. Humans struggle here too: [agreement on N1 is {pub[n1_kappa]} (kappa), against {pub[overall_kappa]} overall](https://www.pubmed.gov/34310277/).
- **Stage changes:** auto-scored segments next to a change of stage are wrong {e[transition][Next to a stage change][auto_error]:.0%} of the time, against {e[transition][Inside a stable run][auto_error]:.0%} elsewhere.
- **Some people:** {m[people_over_limit]} of the {metrics[people]} people had more than {metrics[error_limit]:.0%} error. The worst had {m[worst_person][error]:.0%}, so the average limit is not a promise for any one patient.

## How it works

1. **Load:** cut each night into labelled segments, checked against published counts ([load.py](src/load.py)).
2. **Features:** band power, entropy, wave shape, muscle level and synchrony between channels ([features.py](src/features.py)).
3. **Context:** neighbouring segments, rolling means and per-night z-scores, in SQL ([context.sql](src/context.sql)).
4. **Split by person:** hold out four people at a time, one per age group ([split.py](src/split.py)). Tests check that nobody is in both training and held-out data.
5. **Pick the threshold:** use a second split inside the training people, then apply it unchanged to the held-out people ([triage.py](src/triage.py)).
6. **Uncertainty:** resample people, not segments, {metrics[resamples]:,} times.

## Models

{model_table}

The headline model was picked on the inner split: the simplest one, unless a more complex one automated clearly more. Weighting rare stages did not help the headline measure, so no fold used it.

As a check, the same pipeline gives a macro F1 of {bench[xgboost][macro_f1]:.2f} on subjects 0–19, a subset with [published scores of {pub[benchmark_macro_f1][0]:.2f}–{pub[benchmark_macro_f1][1]:.2f}](https://arxiv.org/pdf/2207.07753). Most of those people were also used to choose features and settings, so this shows the pipeline is sensible, not that it is better.

## Data

The project uses {metrics[nights]} nights ({metrics[segments]:,} segments) from {metrics[people]} healthy adults in four age groups, from the Sleep Cassette part of [Sleep-EDF Expanded](https://www.physionet.org/content/sleep-edfx/1.0.0/). Each night has two brain channels (EEG), one eye channel (EOG), chin-muscle level (EMG) and a technician's labels.

## Limitations

- **Who it covers:** healthy volunteers recorded at home around 1990. Results may not hold for sleep-clinic patients or modern devices.
- **One set of labels per night,** scored under the 1968 rules, with stages 3 and 4 merged into N3.
- **After the fact only:** it uses the following segments and whole-night averages, so it can't score live.
- **Trimming uses the labels:** nights are cut to 30 minutes either side of scored sleep. In real use, someone would have to mark that window.
- **Settings came from young adults:** features and model settings were chosen on 15 other people, all aged 25–34.
- **One faulty recording is included:** on one night of subject 35, an EEG channel is almost a copy of the eye channel. Without that night, the result is {m[without_faulty_night][thresholds_repicked][share]:.0%} at {m[without_faulty_night][thresholds_repicked][error]:.1%} error.

## Run it

Needs Python 3.12 and about 4 GB of disk space. On a Mac, XGBoost may also need `brew install libomp`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.run_all   # downloads the data, then rebuilds every number and chart
python -m pytest
```

This README is generated from [README.template.md](README.template.md) and [results/metrics.json](results/metrics.json).

## Citations

- Kemp B, Zwinderman AH, Tuk B, Kamphuisen HAC, Oberyé JJL. Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG. *IEEE Transactions on Biomedical Engineering* 47(9):1185–1194 (2000).
- Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. *Circulation* 101(23):e215–e220 (2000).

The data is available under the Open Data Commons Attribution License 1.0.
