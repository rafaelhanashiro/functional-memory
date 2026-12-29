# Results site

A minimal static site for showing results, served on Kennel's loopback interface by
`serve.py`, which answers only its own Unix user:

```bash
nohup setsid python3 site/serve.py --port 8765 > <log> 2>&1 < /dev/null &
```

View it through `ssh -fN -o ExitOnForwardFailure=yes -L 8765:127.0.0.1:8765 rafah@kennel.csail.mit.edu`
at http://127.0.0.1:8765. Elsewhere, such as a laptop with Python 3.9 or later, run
`python3 site/serve.py --port 8766` from the repository root and open http://127.0.0.1:8766
(another port while a tunnel holds 8765); edits there are saved in that checkout.

After each website edit, commit and push the website source to `main`, then run
`python3 site/publish.py` from that revision to update `gh-pages`. Verify the changes at
[the public site](https://rafaelhanashiro.github.io/functional-memory/). Use
`python3 site/publish.py --build DIR` to preview the committed snapshot or compare it
with the deployment. The read-only site excludes Literature, Meetings, Plan, Notes
and editing controls. Its replacement modules live in `public/`.

The Literature, Meetings and Notes tabs are the user's own and are kept only in the checkout that
holds their folders, `literature/`, `meeting/` and `notes/`, on the user's laptop. The repository
is public, so `.gitignore` keeps all three out of git: never force-add or commit them. Where a
folder is missing, as on Kennel, `serve.py` leaves that tab's link out of every page and answers
its page, files and API with 404.

Everything the pages load is inside this folder: images in `media/` (those three tabs' in a `media/` folder of their own), result figures in `figures/`, result data in `data/`,
and the Markdown and math libraries in `vendor/`. Only adding a literature link reaches the
internet, to read the link's title.

`literature/papers.json` lists the literature resources in the page's order (title,
authors, year, link, whether the user has seen it, and the category it is filed under, if
any), and `literature/categories.json` the user's own categories in theirs (an id, a name, and
optionally a short Markdown description, shown under the category's name).
The page shows each category's seen and not-seen-yet resources, then those under no category;
an arXiv resource's card links to its PDF, whichever arXiv page was added.
On the page the user adds resources from links, one or several pasted at once (each goes to the
top of the category picked beside the field, with metadata read from its link; several keep their
pasted order), reorders resources and drags them into
another category or half (or files one under another category with the folder on its card),
renames them and switches them between seen and not seen, removes them with the bin on their
card (after asking; the write-up goes too), makes,
renames, describes (the lines icon by the name), moves, and deletes categories (a deleted category's resources stay, under no
category), and edits each resource's write-up, their own Markdown file `literature/<id>.md`
(math in `$...$` and `$$...$$`). The chevron before a category's name hides it down to its
heading, in that browser only (its local storage).
The Meetings page lists the meetings by date, newest first, and adds one for a chosen date,
optionally named. A meeting's page (`meeting.html?date=YYYY-MM-DD`) shows its agenda and
notes, `meeting/<date>-agenda.md` and `meeting/<date>-notes.md`, edited the same way; the
PDF button on either prints it alone, for the print dialog's Save as PDF. Its Edit meeting
button renames the meeting (the name is kept in `meeting/<date>.json`), moves it to another
date, or deletes it after asking. Images pasted or dropped into an editor are stored in `media/`, or
in `literature/media/`, `meeting/media/` or `notes/media/` for those tabs, and linked from the
Markdown; saving any document deletes the images that nothing links to once they are more than a
day old. Commit only images in `media/` that are linked. All of these go through `serve.py`, which
writes the files without committing them.

The result pages draw their tables from `data/*.json`, each written by the generator beside it
from the Transformer++ runs' records and result summaries: `polynomial.py` (Polynomial, with its
chart, and its Initialization and Query-key attention subpages, which `polynomial.js` also draws), `other.py` (Other runs), `dk_scaling.py` (Polynomial's d_K scaling subpage, its d_K = 4 page and that page's Gated powers subpage), `learning_rate.py` (Polynomial’s global learning-rate sweeps at d_K = 64), `coefficient_optimization.py` (degree-four LR and weight-decay sweeps under Diagnostics and the Taylor warmup comparison), `qk_norm.py` (Polynomial's QK Norm subpage), `temperature.py` (Polynomial's Temperature subpage), `scaling.py` (2.5× Chinchilla, 4k sequences and 100M),
`parametrizations.py` (Activations, Dense, and the Inputs and prefactors grid, which `prefactor-grid.js`
draws one kernel, core and degree at a time), `alternatives.py` (Fixed
kernels, MLP, and Piecewise kernels' Splines and Negative-score branches), `fox.py` (FoX / ALiBi / PaTH), `diagnostics.py` (the Diagnostics
pages; it also copies their figures from the result collections that draw them into `figures/`),
`learned_polynomials.py` (`data/learned-polynomials/`: the models and one file per layer of the
learned-weight measurement, which `learned-polynomials.js` draws one layer and head at a time),
`coefficient_substeps.py` (extra updates and the replay figure in the Coefficient optimization diagnostic, whose Taylor warmup table comes from `coefficient_optimization.py`),
`query_coefficient_lr.py` (degree-eight Standard and Split results on the Coefficient sweeps subpage under Polynomial diagnostics → Coefficient optimization),
and `home.py` (the home page's reference model, from `experiments/transformer_pp/recipe.yaml`
and the softmax reference run's parameter count). `results.js` draws the tables of all but the
first two from cells the generators format. A cell or page text can carry an inline definition: a
`.definition-term` button whose `popovertarget` names a `.definition-popup`, which `definitions.js`
shows on hover, focus or tap.

Truncated powers and the softmax comparison on Global learning-rate sweeps share
`data/truncated_powers.json`. For each attention variant, Truncated powers selects
the completed run with the lowest validation perplexity across initial log gains and learning
rates, keeping selection order on exact ties. Best and final perplexity come from
that run. Its initial log gain and learning rate appear together in the expandable table.
The second expandable table lists all completed configurations by best validation PPL.
Shared and per-degree gains are separate variants for L1 TPA and the softmax mixture.
The tables report the initial log gain γ(0) for each head. For example, −ln 4
gives an initial score multiplier of ¼. A dagger marks runs with two parameters
for one gain. A two-gain model learns one gain per term.
Unfinished runs appear last and do not enter the selection. The learning-rate
page keeps all tested initial log gains and learning rates for softmax and full TPA and shows
the best values through each milestone for completed runs and the actual
evaluations at the latest steps reached by unfinished runs. Dashes mark
evaluations that have yet to happen.
For a requested refresh, check Slurm and pass held run IDs with `--paused` and
runs waiting for resources with `--queued`. Use `--interrupted` when the scheduler
job ended and the incomplete run's record still shows it as active. Update or omit
these flags as needed.
While the runs are in separate worktrees, run from the repository root.

```bash
python3 site/data/truncated_powers.py --runs experiments/transformer_pp/runs \
  worktrees/{b1,b1-canonical,tpa-cutoffs-softmax,tpa-l1,tpa-l1-r4,tpa-l1-r2-r3,softmax-lr4,softmax-lr5,softmax-lr6}/experiments/transformer_pp/runs \
  worktrees/{tpa-softmax-mixture,tpa-degree-gains,tpa-l1-r4-lr5}/experiments/transformer_pp/runs
```

The Time series tab (`time-series.html`) links to [GIFT-Eval](time-series-bea.html),
[Electricity](time-series-electricity.html) and the [ETTh1 study](../experiments/etth1/results/README.md).

GIFT-Eval compares six pretrained models across 97 configurations. Its Data,
Training, Models, Results and Metrics tabs share the text in `text/time-series-bea/`.
From the repository root, run `python -m results.time_series_bea.report` to
regenerate `site/data/time-series-bea.json` and the [comparison table](../results/time_series_bea/README.md)
from the six [selected runs](../results/time_series_bea/selection.yaml).

Electricity uses split-variance
sMSE on unseen customers. `#results` shows 200 model-size and 450 head-count
runs (100 shared). At each size the comparison pairs the same seeds across all ten
models (5, 5 and 10 seeds, respectively).
`#horizon` pools 765 day-conditioned runs and 405 controls across nine models.
Each size and head count has five paired seeds. `#stability` covers 240 paired trials,
including 60 primary pairs, plus six additional TPA pairs at 23M.
`#training` compares the supervision objectives.
Forecasts are direct. Ridge is a separate baseline. `#ablations` covers the secondary
experiments on customer subsets, patch length, supervision, learning rate,
training duration and attention variants.

[The selection](data/electricity-runs.csv) lists each setting once, with run IDs in seed
order. `layers_budget` denotes the corresponding Transformer++ depth, including for
the size-matched GDN. Each row pins the SHA256 of the concatenated binary digests
of its runs (configuration, completion or numerical failure, and metrics when present).
The [ablation selection](data/electricity-ablations.csv) groups runs by the training
settings shown in those tables. Its space-separated seeds and IDs align with the
outcome letters C (complete) and N (numerical failure). The two selections overlap.
Together they identify 4,804 distinct runs, including standalone Ridge. Of these,
4,692 completed and 112 stopped on numerical checks. A numerical failure leaves
the corresponding mean undefined.
The site requires only the generated JSON and static assets to serve its tables.

The generator reads only the pinned runs. While the L1 runs reside in a separate worktree, supply
both run directories from the repository root on Kennel.

```sh
python3 site/data/time_series.py --runs experiments/electricity/runs \
  "$HOME/.codex/worktrees/electricity-tpa-l1/functional-memory/experiments/electricity/runs"
```

Once all listed IDs are in `experiments/electricity/runs/`, use
`python3 site/data/time_series.py`. The generator checks
the earliest validation minimum and reports completed forecasts on the same 336-hour
test context except for the explicit context comparison. Intervals average differences
within each seed before calculating the paired Student interval.

The home page, `index.html`, which the site's name in every header links to, introduces the
project in its text and shows the reference model under it.

The result pages' text and titles are the user's, edited on the page: the pencil in the header
switches a page to editing, where clicking a text, or an empty place for one, opens the shared
editor, and clicking a title edits it in place (`text.js`). There is a place for text under each
page's title, over each table or figure (an intro), and under it (notes); each is Markdown with
math in `text/<page>/<name>.md`, which `serve.py` lists for the page and saves, deleting a text
the user empties. The titles are the page's own heading, its section headings (`data-title`),
and the banners naming other pages; a renamed one is kept in `text/<page>/titles.json` (key
`title` for the page itself, which also renames its banners, back links, and browser tab), and
clearing it restores the original. Like the meetings' files, these are the user's once written:
never overwrite, regenerate, or delete them, and commit their edits only when the user asks. New
content the user asks for may add new texts. Rerun a generator only when the user asks for newer
results. Every perplexity on the site is the run's validation-best value, never the terminal
one, which the Runs page says once (its text) rather than every table or plot; a percentage
change is labeled minimally, as (% vs exp); RoPE is assumed and never named, while runs without
it say NoPE; the overfitting fits report perplexity on the batch they fit. Every figure in
`figures/` is copied byte for byte, by a generator here, from the result collection that draws
it; the Activations page's saturation figure is shown by that page's L2 notes text. The Input
dependence page reads its table from the [matched calibration-mean and Taylor evaluations](../experiments/transformer_pp/results/diagnostics/input_dependence/matched_calibration_mean/README.md).

## Plan

The Plan tab (`queue.html`) starts with the user's notes (`text/queue/notes.md`, edited with the
pencil like the pages' texts), then lists the runs the user plans and the runs in progress, each
list a sequence of runs
and named groups of runs, in `queue/runs.json`. A planned run's checkbox moves it to In progress;
an active run's checkbox closes it out after asking, and its arrow sends it back; a moved run joins
the group of the same name on the other side. Every change saves both lists through `serve.py`
(`/api/queue`), which refuses a save made against an older revision. The file is the user's: never
write, reset, or regenerate it, and commit it only when asked.

For each new experiment group, put one dedicated teal box directly under both lists, newest
group first. Follow the [four-band example](text/queue/four-band.md). In `queue.html`, give the
section a stable `id`, a descriptive `aria-label` and the classes `queue-box queue-box-b1`.
Use its `id` as the child text block's `data-text` and save its editable Markdown in
`text/queue/<id>.md`. Keep the scientific question, matched controls, shared settings and
diagnostics together. Give each configuration a row with its run ID and Slurm job ID when
available. Update the same box for follow-up runs and preserve edits to existing text.
Check the served Plan page and `/api/text/queue` in the primary checkout. Plan is excluded
from the public site.

The blue, violet and orange boxes hold the user's running notes for Kennel, ORCD and Gemini.
The cyan box tracks the temperature sweep, and the green box tracks the polynomial
gradient-dynamics diagnostics. Boxes stay hidden while empty.

## Notes

The Notes tab (`notes.html`) lists the user's notes, most recently edited first with the date of
that edit, and adds one under a chosen name. A note's page (`notes.html?note=<id>`) shows its
text, `notes/<id>.md`, edited like a meeting's agenda; its Edit note button renames it or deletes
it after asking. `notes/<id>.json` keeps the note's name and when its text was last saved
(`serve.py` records it on each save); the id comes from the name the note was added with and stays
when it is renamed.

The Literature, Meetings and Notes files (everything in `literature/`, `meeting/` and `notes/`,
with the images in their `media/` folders) belong to the user, who edits them live: never write,
reset, or regenerate them, and never stage or commit them.

A run at another model size or token budget belongs on that scaling's page under Other scalings
(100M, 2.5× Chinchilla, 4k sequences), whatever its mechanism; the reference shape's 1× runs go on
their mechanism's page (user, 2026-11-19).

The standing instruction to add experiment boxes applies only to Plan. Change other site
content only on the user's explicit instruction, even when newer results exist.
