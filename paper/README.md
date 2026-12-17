# Orbitals — paper package

IEEE conference-format manuscript describing the Orbitals phone + Mac 6DoF VR
system. Everything in `main.pdf` is generated from the sources here; nothing is
hand-typed into the PDF.

```
paper/
  main.tex              manuscript (IEEEtran, conference, A4)
  refs.bib              bibliography, generated from Crossref/arXiv records
  Makefile              build + figure + data targets
  main.pdf              compiled paper
  figures/
    fig_architecture.tex/.pdf
    fig_tracking.tex/.pdf
    fig_protocol.tex/.pdf
    fig_pipeline.tex/.pdf
    fig_cost.tex/.pdf
    fig_stages.tex/.pdf
    fig_frame.png       rendered stereo frame (1024x576)
  data/
    measurements.json   raw campaign output (means, CI, SD, min, max, n)
    plot_cost.csv       per-eye resolution sweep
    stages.csv          per-stage timings
    pipeline.csv        per-frame samples
  experiments/
    measure.py          timing campaign
    build_bib.py        Crossref/arXiv -> refs.bib
```

## Build

```sh
cd paper
make            # pdflatex, bibtex, pdflatex x2
make figures    # rebuild standalone TikZ figures
make data       # re-run the timing campaign (~2 min)
```

TinyTeX is expected at `~/Library/TinyTeX/bin/universal-darwin`; override with
`make TINYTEX=/path/to/bin`. Required packages beyond a base install:
`ieeetran`, `pgf`, `pgfplots`, `standalone`, `booktabs`, `siunitx`, `cite`,
`float`, `psnfss`, `courier`.

The build currently reports 0 overfull boxes, 0 undefined citations and 0
undefined references, and produces 12 pages.

## What the numbers mean

All performance figures are means over 5 trials x 50 frames, with 95 %
confidence intervals (Student *t*, df = 4) computed over the trial means. The
exception is the application-loop measurement, which uses 3 trials and is
labelled as such. The interval half-width is reported, not the standard
deviation, because the interval is what bounds the claim.

The live phone numbers (15.0–16.2 host fps, 19–20 presented fps, 0.1–3.8 %
datagram loss, 307/307 camera frames, 130–150 ms VIO) come from a **single
pilot session** on one device and one router. They are described as an
observation, not a distribution, everywhere they appear.

## Reproducibility checklist

- [x] Complete Python and Kotlin sources for every component described.
- [x] Shipped configuration committed (`config/mac.json`).
- [x] Timing harness regenerates every table and chart (`experiments/measure.py`).
- [x] Bibliography generated from resolver output, not typed by hand
      (`experiments/build_bib.py`).
- [x] 413 automated tests run without hardware (`pytest`).
- [x] Device, host, OS and library versions disclosed (Tables I and III).
- [x] Unmeasured quantities marked as such rather than estimated (Table V).
- [x] Author name and affiliation (`Mahanth Maripudi`, independent research).
- [ ] Motion-to-photon latency, tracking accuracy, thermal, power and user study
      — see below.

## Experiments still required

None of these are in the paper, and none are estimated anywhere in it.

| Quantity | Experiment |
|---|---|
| Motion-to-photon latency | Photodiode + high-speed camera, known display pattern |
| Latency jitter | Run-time estimator (Stauffert et al.) |
| Pose accuracy (ATE/RPE) | Optical motion-capture ground truth |
| Drift over 10 min | Static and dynamic dwell trials |
| Frame-rate stability | 30-min session with thermal logging |
| Power draw | USB power monitor, phone and host |
| Loss vs. conditions | Controlled router impairment matrix |
| Hand-tracking accuracy | Labelled landmark set recorded on device |
| Comfort / sickness | SSQ plus task study, n >= 12 |
| Multi-device scaling | Two phones, one host, shared scene |

## Publication category and venue

**Category.** Systems / applications paper with a strong measurement component
— not an algorithms paper. The tracking and rendering methods are deliberately
standard; the contribution is the decomposition, the transport behaviour, and
the reproducible evaluation harness. Realistic length: 8–10 pages plus
references; the current draft is 12 and could lose the protocol subsection
detail for a stricter limit.

**Venues that fit (suggestions, not a submission record):**

- **IEEE VR** (IEEE Conference on Virtual Reality and 3D User Interfaces) —
  best topical fit for a low-cost 6DoF system; full paper or poster.
- **IEEE ISMAR** (International Symposium on Mixed and Augmented Reality) —
  good fit if the passthrough/inside-out angle is emphasised.
- **ACM MMSys** — strong fit for the transport and remote-rendering
  measurements; systems track.
- **ACM MobiSys / MobiCom** (poster or short paper) — fits the phone-as-thin-
  client and wireless-loss story.
- **IEEE ICME** — fit for the rendering-cost and codec measurements.
- **IEEE VRW / ISMAR adjunct** — appropriate for the current evidence level,
  where latency and accuracy are still unmeasured.

No conference, submission ID, acceptance status or publication detail is
claimed anywhere in `main.tex`. The author block is intentionally anonymous.

## Known issues in the draft

- The software rasteriser is the binding constraint on frame rate; the paper
  says so rather than hiding it, but a reviewer will ask for a GPU comparison.
- The optical distortion coefficients are generic, not calibrated.
- The 45 % datagram-loss observation at 9 kB fragments was seen in one session;
  it is reported as an engineering indication, not a characterised result.
- `fig_frame.png` is an offline render without camera backdrop; the caption
  states this.
