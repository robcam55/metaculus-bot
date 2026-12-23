# rc_trader's Metaculus forecasting bot

A Claude-based bot for Metaculus's AI forecasting tournament (FutureEval). It is built on
Metaculus's template bot (`Metaculus/metac-bot-template` at commit `6dab04c`); the
template's own README follows below. This bot is the external accuracy lab for rc_trader,
a personal forecasting and paper-trading project. The tournament scores hundreds of
questions a season against professional forecasters, with no money at risk.

## Evaluating the s6 changes

The first forecast summary in each report carries an explicit setup line: `Setup: s6`
from 2026-12-13, `Setup: s7` since the fixes in the 2026-12-17 entry under "Why it's
built this way", and `Setup: s8` since Opus 5.6 forecasts. The s6 code checks whether a
binary event may have qualified already and separates the event window from forecast
close and adjudication. All research settings use these changes. The panel sizes, model
choices, mixture and spending limits stayed the same in s6 and s7.

**Answer checks.** Standard final probabilities and option lists are read directly. For
supported variants, the parser sees only the final lines and its output must agree with
them. Numeric and date forecasts still use the parser for units and times. The bot
checks the levels, ordering, plain numbers and ISO dates. A reported cutoff, missing
answer, ambiguous labels or inconsistent parse fails that member. A yes/no reply that
states its answer more than once passes when it ends with its answer and every statement
gives the same number (since s7); two different numbers still fail it. A completed curve
with fewer levels still follows the existing short-answer policy. Watch member failures
and missed questions when first running this version.

### Trying the research changes

The tournament workflow reads the repository variable `RESEARCH_STRATEGY`. The manual
Test Bot uses its own `research_strategy` input in the testing area.

| Setting | Assignment |
| --- | --- |
| `control` or unset | Existing research path with the s6 answer checks. |
| `targeted` | Question-specific research for every supported question. |
| `split` | Assign each question to one path with a stable, approximately even hash of its ID. Retrying a question keeps the assignment. |

The targeted path asks for the deciding source, dated observations, relevant history,
contradictory evidence and directly comparable contracts. The brief varies for events,
counts, prices, time series, options and dates. An available web fetch goes to the named
source first. The bot distinguishes a document citation from a cited URL, a search
result and an attempted fetch. For a market to qualify as a candidate, the reported
settlement terms must match across seven fields, with a cited URL, a timestamped price,
current status and a positive liquidity measure. The model must check the underlying
evidence. These checks cannot establish the truth of the extracted terms or claims.

If both web research and suitable dated AskNews articles are available and at least
two primary slots are running, one primary receives only filtered news. Others keep
the combined evidence. This reuses existing calls. A single primary retains the full
report. Conditional questions stay on control. To stop the research experiment, set
`RESEARCH_STRATEGY` to `control` or remove it. Rolling back the answer checks requires
reverting the code.

Test the paths on synthetic or testing-area questions first, or on tournament questions that
have closed (the Test Bot's "closed" input, which posts nothing). Keep one autonomous
tournament forecast and its comment. Never preview live or upcoming tournament
forecasts for tuning. Choose an evaluation window before the split, keep other
settings stable and compare within tournaments. Check submission rates and costs
alongside score differences. The split compares different questions. Correlated events
and selective failures can make its standard errors too optimistic. s7 changed how both
halves of the split read pages, partway through it: see rule I in [JUDGING.md](JUDGING.md).

### Reading the weekly review

**Confirmed submissions** matches resolved, scored FutureEval and MiniBench questions
to accepted payloads by question, post and submission time. The weekly review checks
categorical probabilities against the review and numeric bin mass against the official
baseline score when available. It counts exclusions separately. Before logging began
the review had no exact grids. Historical comment ranges and Rule C remain available
as proxies under the existing [judging rules](JUDGING.md).

* A numeric, discrete or date outcome contributes one observation. Its probability bin
  spans an interval on the submitted CDF. Its fractional overlap with the bottom 10%,
  middle 80% and top 10% measures calibration even for wide discrete bins. The table
  also compares actual outside outcomes with the summed probability assigned there.
* Each paired model comparison removes every draw of one model and reapplies the
  aggregation and serialization rules locally, at submission time. Positive points
  favor the full panel. No alternative goes to Metaculus. A single-model panel has no
  removal comparison.
* The split table uses only split assignments, including fallbacks, and leaves out questions
  the second forecaster was averaged into. A news-only count shows how often that view reached
  the panel. Its subgroup average is descriptive.
* These tables don't split by setup: s6 and later ones share each row, the tail calibration
  included. The scorecard's "By setup" rows keep them apart. In the comparisons that remove
  one model, an outside model gets a row for each version of Opus it forecast beside.
* The "Second forecaster" table appears once a question that forecaster worked on has been
  scored. On each question it compares its own forecast, and the even average of the two, with
  the panel's. A question it gave no forecast for counts as 0, because the panel's stands. The
  model comparisons above stay about the panel alone.

**Storage.** The tournament workflow appends authenticated encrypted records to
`submissions.fernet`. They contain IDs, times, commit, research settings, check
summaries, model IDs, submitted probabilities, scales and model-removal alternatives. Where
the second forecaster ran they also hold its kind, status, time, cost, counts and forecast, and
the panel's own forecast. A question it worked on and that then wasn't posted gets a line of its
own, without a forecast. Question prose, model replies and
credentials are excluded from this log. The existing workflow logs and posted comments have
their own visibility.

Prefer setting a stable random `SUBMISSION_LOG_KEY` repository **secret** before the
first run. Otherwise the bot derives a separate encryption key from `METACULUS_TOKEN`.
Changing the source secret makes older records unreadable without the old secret.
Keep it available privately for recovery. The cumulative Actions cache can be evicted.
Each posting run saves its encrypted additions as a recovery artifact, and the weekly
review archives the encrypted snapshot it found, both with 90-day retention. To recover
locally, append complete missing lines from the per-run artifacts to the snapshot once.
Duplicate submissions are excluded as ambiguous. Set `SUBMISSION_LOG` to that file
and provide the original secret in the environment before running
`poetry run python scorecard.py review.json`. Missing or damaged logs leave historical
measures available. Logging is off locally unless a path is set.

## What's different from the template

The changes are in `main.py` (`RcForecastBot`), `budget.py`, `spend.py`, `alerts.py`,
`forecast_guards.py`, `clock_watchdog.py`, `model_watch.py`, `research_watch.py`,
`scorecard.py` and `agent_forecaster.py`:
- **Claude models, on Metaculus's credits first.**
  - Metaculus's donated OpenRouter credits (`OPENROUTER_API_KEY`) pay before a personal
    `ANTHROPIC_API_KEY`.
  - They never pay for the Metaculus Cup, because Metaculus gives them for FutureEval and
    MiniBench only.
  - On the credits, the pacing tier below picks Opus 5.6 or Sonnet 5.6. The Cup's personal
    key runs Sonnet 5.6.
  - **Your own key takes over when the credits run out.** Once they can't pay for another
    question above the $2 reserve (at most $2.65 left at `opus-3`; at measured costs the
    last credits run usually ends a little under $2), and if `ANTHROPIC_API_KEY` is set,
    FutureEval and MiniBench run on your key at
    `opus-3` (or the tier `BUDGET_TIER` pins), with the same research. The cap is the
    monthly spend limit on the key's workspace in the Claude Console, which Anthropic
    enforces; at the limit the bot pauses quietly until the 1st. Each run checks the key
    with one tiny request before it spends anything else on it. Since 2026-11-23 the
    tournament workflow sets `PAY_WITH: own-key`, so a Metaculus top-up no longer moves the
    bot back onto the credits: one issue says it arrived, and going back is a one-line pull
    request (see "Why it's built this way"). A run that can't read the credits'
    balance, or has no OpenRouter key at all, also runs on your key, the same way.

  Haiku 5.5 parses in every case, at low effort. These models reject sampling parameters,
  so none are sent. On Anthropic's own API the forecasters think at `high` effort
  (`FORECASTER_EFFORT`; Opus 5.6 defaults to `medium`), and so does research. Each of those
  replies may run to 32,000 tokens (parsing 8,000), where litellm's default of 4,096 would
  leave Opus 5.6, Sonnet 5.6 and Haiku 5.5, which always think, too little room.
- **Paced spending (`budget.py`).** Metaculus funds the key in steps:
  - about $100 to start;
  - more automatically after above-average MiniBench results;
  - possibly a bonus for open-source bots.

  Each run reads the key's balance from OpenRouter. For each tournament it picks the
  richest tier the balance can pay for over four weeks of expected questions (about 35
  FutureEval and 30 MiniBench a week):

  | Tier | Forecasts per question | Estimated cost per question |
  |---|---|---|
  | `opus-5` | 5 × Opus 5.6 | $0.40 |
  | `opus-3` | 3 × Opus 5.6 | $0.30 |
  | `sonnet-3` | 3 × Sonnet 5.6 | $0.23 |
  | `sonnet-1` | 1 × Sonnet 5.6, the last resort | $0.18 |

  The estimates are about 40% above the first live test (2026-10-02): `opus-3` cost $0.13
  to $0.35 a question, $0.21 on average, and web-search research was most of it.
  - **MiniBench first.** MiniBench results decide further funding, so MiniBench never runs
    below FutureEval. At $100, FutureEval runs `opus-3` and MiniBench `opus-5`; from about
    $106, both run `opus-5`.
  - **The last week.** When even `sonnet-3` can't pay for a week of questions (below
    about $17), both tournaments drop to `sonnet-1`, so the last of the credit covers more
    questions. Research is most of a question's cost, so this stretches it by only about a
    quarter.
  - **A pin skips the ladder.** `BUDGET_TIER` pins one tier for both tournaments, and
    then neither the ladder nor the last week applies; the floor still does. It has
    pinned `opus-3` since 2026-10-07.
  - **Never runs dry.** One run takes no more questions than the balance above $2 covers
    at measured costs ($0.65 a question at `opus-3`, $0.75 at `opus-5`, $0.55 at
    `sonnet-3`, $0.50 at `sonnet-1`), not at the estimates above, and the $2 reserve
    absorbs a costly question. When the balance can't pay for one more question at the
    tier, the credits stop: your own key takes over if it is set, and otherwise the bot
    pauses and says so. A balance that can't be read is tried once more.
  - **Top-ups are seen at once and used when you say.** When Metaculus raises the key,
    the next run sees it and opens one issue. The tournament runs stay on your own key
    until the workflow's `PAY_WITH: own-key` line is changed (2026-11-23).
  - **Measured spend.** Each run's page on GitHub shows the balance, what each tier cost
    per question, and a table per tournament of what each question cost: each research
    source, each forecast, and parsing with the research summary (`spend.py`).
    - The costs are OpenRouter's own figures for every model call, recorded as each
      response returns, retries and questions left waiting for research included. The log
      has one `Spend:` line per call, which also says why the model stopped writing
      (`stop`: it finished; `length`: it was cut at the token cap).
    - OpenRouter's balance lags by minutes, so the bot reads it once, at the start of a
      run. The next run's starting balance is the check on this run's figures.
    - Until 2026-10-09 the costs came from litellm's price list, which ran about 12% below
      the balance. Then litellm dropped OpenRouter's models from the list, and every run
      page read $0.00. Pacing works from the balance, so it wasn't affected.
    - Recalibrate the estimates in `budget.py` from these numbers.
  - **Alerts as GitHub issues.** The bot opens an issue, which emails the repository's
    owner, the first time the credits fall below $15, when they run out, when your own
    key hits its spend limit or is rejected, when a question goes out with none of the
    extra forecasters' forecasts, when one of those models answers nothing in a run while
    another still does (one unreadable answer aside), when three questions in a row go out
    without the [second forecaster](#second-forecaster) while it is on, when a forecast posts
    without its comment, and when the
    Cloudflare clock stops. Each event opens one issue, never again for the same credit
    limit or question, so there's no stream of red runs. Your key's alerts, the extra
    forecasters' and the clock's count only while their issue is open: close it once
    fixed, and a repeat opens a new one.
- **Two independent research sources per research report.**
  - AskNews news search: by default one latest-news call per question, to fit the free
    tier's 1,000 calls a month. The template's version uses six. `ASKNEWS_STRATEGY` and
    `ASKNEWS_ARTICLES` change this without a code change.
  - A search-backed model: Sonnet 5.6 with OpenRouter's `:online` (Anthropic's own web search,
    which Metaculus's credits cover). On your own key, Sonnet 5.6 calls Anthropic's web
    search and fetch tools directly (`web_search_20260209` and `web_fetch_20260309`, with
    `allowed_callers`, not from inside code), up to five searches and two page fetches a
    question, with a note giving that allowance and an order of priorities. Each round of
    results is cached for the next search, and its sources are kept (pages it opened
    listed first when cited). A page is opened as it is now, not from a stored copy
    (`use_cache: false`), and runs up to 25,000 tokens (a PDF has no cap). It can't open
    metaculus.com. `RESEARCH_WEB_FETCH=false` turns fetch off. Or Perplexity, with its own key. Its
    prompt carries the question's
    background, and asks for:
    - the source the resolution criteria name, opened first where it can be: its latest
      value or status, any schedule or prediction it publishes for the period, and whether
      the outcome already looks settled;
    - a searched base rate, as a count with its period;
    - for a price or data series, its latest value and typical daily move;
    - for each of Polymarket, Kalshi, Manifold and Metaculus, a forecast on the question
      or a close one, or "not found" (the tournament's rules allow published forecasts).

  Every prompt, the search-backed model's and the forecasters', carries today's date and
  the question's opening, close and resolution times.

  If one source fails, the other still feeds the forecast, with one exception: when the
  web research (Claude with search) fails or comes back empty, a question that a later
  run can still reach waits once for that run and fresh research, and the run stays
  green. The second time, it goes ahead on what AskNews found. Research that came back
  with text also counts as degraded when its tools failed (below), though it still feeds
  the forecast. If every source fails (an AskNews search that finds nothing, or a web search
  cut short, counts as failed), the question isn't forecast blind:
  - It waits for the next run, 20 minutes later, and turns this run red.
  - A question closing within 45 minutes gets no further try. It is forecast without
    research, and the forecasters are told so.
  - With `RESEARCH_REPORTS` above 1, a report whose sources all fail is dropped, and the
    question is forecast from the reports that found research.
- **A report on each run's page.** For each tournament: how many questions were open, how
  many not yet forecast, and how many the run took. Then the research sources that are set
  up, and how many searches each returned, with the error types of any that failed ("spend
  limit" for a refusal at a spend limit).
  - A failing source leaves the run green. It shows in this table and as a "Research
    source failed" warning annotation on the run's summary.
  - A research line counts what the web tools did: searches that brought back pages,
    error codes, fetches tried, code runs and degraded reports. A degraded report adds a
    "Research degraded" annotation, and 6 degraded of the last 12 opens one issue a week.
    The run stays green.
  - An idle run still lists the sources, so new AskNews keys show up within 20 minutes.
  - A red run whose job reads "cancelled" after about 15 minutes, with no steps and no log,
    never got a GitHub runner, so the bot never started. Nothing needs fixing: the next run
    20 minutes later takes the questions. A red run from the bot itself has a failed "Run
    bot" step and names the questions in its log.
- **A comment that keeps its sections.** Metaculus gets one comment per forecast, with
  `# SUMMARY`, `# RESEARCH` and `# FORECASTS` sections that `forecasting-tools` and
  `bot-review` find by position. Headings inside research and the research summary are kept
  as bold lines, so they can't add or shift a section.
- **Several predictions per question** from one research report: three or five by tier,
  on Metaculus's credits or on your own key after them; five on the Cup. With four or
  more, binary questions use a trimmed mean (dropping the highest and lowest), which beat
  the median in Halawi et al. (2024). With three they use the package's median. Numeric,
  discrete and date questions use the mixture of the forecasts (their mean CDF), less any
  whose range lies well clear of the others' (a misread unit), which is wider where
  they disagree than the package's median.
- **Guards for forecasting-tools 0.2.92 (`forecast_guards.py`).** One forecaster's answer
  could sink a whole question there, after its research was paid for. Numeric
  percentiles repeated at an open lower bound made a CDF that failed the question or froze
  the run until its timeout (bounded now, as in 0.3.5); a confident multiple-choice answer
  with several 0% options, or a sum a little off 100%, failed on every retry (parsed
  leniently now, each option floored at 1%). A number or date answer whose percentiles
  stop short of the 10th or the 90th gets a warning line in the run log; nothing is
  left out for being short. The same file draws the tails of a number or date curve (since
  s7): right at the 10th and 90th percentiles the probability drops by about half and fades
  from there, where the package dropped it about eightfold to a low straight line, and a
  value stated at a closed bound stays there.
- **Forecast prompts with specific rules.**
  - Yes/no: restate exactly what must happen, by when and per which source; an outside
    view, with a yearly base rate converted to the days left (from a share of years or a
    count of events, and not rescaled when it already covers such a window); the status
    quo read from the named source, and whether it means nothing changes or a process
    reaching its scheduled end; announced target dates as plans, not promises; a search
    that finds nothing as no evidence; a liquid, closely matched market as strong evidence;
    price thresholds read off a distribution of where the price will be, with touching a
    level before the deadline more likely than being past it on the day (about twice with
    intraday prices over weeks, 1.2 to 1.5 times on daily closes over days to two weeks);
    and a check of the number in both directions, in place of the old one-sided "models
    over-predict Yes" step.
  - Multiple choice: how often the favourite actually wins, how it would fail, and the
    same market rule.
  - Numeric and date: the range's width set by how forecastable the quantity is, in
    place of the template's "set wide intervals", with room for revised reports; for traded
    prices, a floor of about 1.3 x the daily volatility (the standard deviation of daily %
    changes) x the square root of the days it trades on each side, wider again with
    earnings or another scheduled release in the window.
  - Each forecast's reasoning and its line in the posted summary name the model that made
    it, for the scorecard's per-model tables. After a refusal they name the one asked first,
    and the reasoning says which model answered.
- **Operational changes.**
  - The Fall 2026 tournament ids are built in, because the pinned `forecasting-tools`
    still points at Summer. `AIB_TOURNAMENT_ID`, `MINIBENCH_ID` and `METACULUS_CUP_ID`
    override them for later seasons.
  - GitHub fires a 20-minute schedule only about five times a day, and FutureEval
    questions stay open for 1.5 hours (3 for now). So a Cloudflare Worker (`trigger/`)
    starts the workflow every 20 minutes. GitHub's schedule is kept as a backup, in a
    workflow of its own (`backup_clock.yaml`), so GitHub's 60-day pause can't stop the
    tournament workflow. Each backup tick also checks the Worker is still starting runs
    (`clock_watchdog.py`) and opens an issue if not. Both clocks stay off until you set
    `BOT_ENABLED`.
  - One run forecasts at most 25 new questions, soonest-closing first, so a new MiniBench
    round can't outlast the 60-minute timeout. The rest wait 20 minutes for the next run.
  - The Metaculus Cup workflow is manual-only.
  - **New Claude models are flagged, not switched to.** Once a day `model_watch.yaml`
    lists the models your key can use and opens one issue for each Claude model released
    since 2026-10-28 that the bot doesn't run, saying which role it could take and how to
    try it. It also opens an issue if a model the bot runs drops off the list, or the older
    Opus that answers after a refusal. The Test Bot's model inputs try a new
    model on bot-testing-area questions without a code change (Setup, step 10).
- **A calibration scorecard in the weekly review (`scorecard.py`).** Mean spot peer score
  per question with its standard error, by tournament and type; binary calibration;
  where numeric outcomes fell against the forecasters' 10th and 90th percentiles; the
  probability given to the winning option on multiple choice; mean spot peer by kind of
  question (prices and markets, status on a date, sports, reported counts, other, from the
  title), before and under the 2026-10-30 rules, by setup (`setups.py`), and the
  aggregate against its own members and each model against the most common one, once for
  each version of the panel's Opus.
  [JUDGING.md](JUDGING.md) says which rows judge which change, written before their data
  arrived. Each run's page names the setup it ran.

- **A missed-question check, weekly and daily (`missed_check.py`).** Every FutureEval
  and MiniBench question that closed in the last 8 days without a forecast from the bot's
  account, linked, with what to look for in the logs. It runs in the Monday review and
  once a day beside the model watch. One issue opens for each week that has a miss. It
  should read 0.
- **A second forecaster that does its own research (`agent_forecaster.py`), off by
  default.** See [Second forecaster](#second-forecaster).

Offline checks need no keys. Run `python tests/check_rc_bot.py`,
`python -m unittest discover -s tests -p "test_*.py"` and `node trigger/test.mjs`.
They also run on every pull
request and push to `main`, on the packages `poetry.lock` pins, which the forecasting runs
install (`.github/workflows/checks.yaml`). A local virtualenv can drift from the lock: a
newer local litellm once hid a call that crashes on the pinned one.

## Second forecaster

`agent_forecaster.py` is one Claude Opus 5.6 conversation a question that searches the web,
opens live pages, runs code and writes its own forecast. The bot then posts the even average
of the panel's forecast and this one. It is off by default, and no setting alone makes its
forecasts count in a tournament.

**Why.** The panel's forecasts all read the same two short research reports. None of them can
look anything up or calculate anything, so they miss the same facts together. The
[December audit](https://claude.ai/artifact/7u8Ls1kiZH2fzkJPRWzjP2) expects about 3 points more
a question (1 to 5) from averaging a forecaster like this one half and half with the panel.
That is an estimate: nothing has been measured on the live bot. It was made beside the Opus 5.5
panel, and part of it is the same gain that Opus 5.6 brings (s8), so the two don't add up.

The repository variable `AGENT_MODE` sets it: on GitHub, Settings → Secrets and variables →
Actions → Variables. A value saved there as a secret is never read.

| `AGENT_MODE` | What happens in FutureEval and MiniBench |
|---|---|
| empty, `off` | Nothing. This is the default. |
| `blend` | The bot posts the even average of the two, if the newest setup in `setups.py` says `agent=True`. Without that this forecaster stays off, and every run says so. |
| `blend:both` | The same, and its code can open pages too, for data files and long tables. Pages opened that way can go past the limit of 10 below. |

It runs on `ANTHROPIC_API_KEY` only, never on Metaculus's credits, and never in the Metaculus
Cup. A mistyped value turns it off and doesn't stop the bot; the run's page says so. It
doesn't take date questions; none of the 363 posts saved this season was one.

**What it is told.** The question's own text, background, criteria and fine print, its options
or its range and unit, today's date, and when the question opened, closes and should resolve.
Also what AskNews found, as leads to check: each article's title, a paragraph of it and its
link. Never the panel's web research, the panel's forecasts or the question's address. It can't
open metaculus.com, or two sites that publish what other bots forecast there.

**What one question may use.** 8 searches, 10 pages of up to 25,000 tokens each, code, and 8
addresses it worked out itself. A PDF comes whole, however long it is. The searches and pages
start over after a reminder. Once a question has cost $3.00 it gets one last request, to write
its answer in, so it can end up costing more. It is cut off after 10 minutes. The dearest
questions reviewers could make up, against a stand-in for Anthropic's server, came to about $8,
and to about $10 with long PDFs. Four questions run at once, and none starts later than 25 minutes
into a run.

**Its trial.** On 2026-12-17, on Opus 5.5, it answered 20 of 20 closed questions as `blend:both`,
with nothing posted ([the run](https://github.com/robcam55/metaculus-bot/actions/runs/50134525044)).
An answer took 71 seconds on average (20 to 149) and cost $0.70 ($0.38 to $1.10). That shows it
works and what it costs, not whether it forecasts better. Since s8 it runs on Opus 5.6. There it
answered 10 of 10 closed questions on 2026-12-23, the same way ([the run](https://github.com/robcam55/metaculus-bot/actions/runs/51407309451)),
in 36 seconds on average (22 to 47) and for $0.74 ($0.33 to $1.24). Rule J's repeat is met.

**When something goes wrong.** The panel's forecast stands alone: after an error, a time or
cost limit, an answer that can't be read after one reminder, or a refusal by Anthropic's safety
checks (no other model takes over). If it had already given an answer that could be read, and
hasn't changed it since, that one counts. The bot stops waiting for it 10 minutes before a
question closes, and an issue opens once 3 questions in a row went out without it. When its work
on a question has cost something and nothing is posted, the next run takes the question up again
and pays again; after 2 such tries the question is the panel's alone.

**Runs take longer.** A question is posted once both forecasts are in: usually a minute or two
later than without it, and at most about 10. When more than four questions arrive at once the
others wait for a place, and the last can be posted about 35 minutes into the run. The second
tournament's questions are read only after the first one's are posted.

**What others can see.** The logs are public. They get its search words, the addresses it
opened, counts, and its reports and answers, readable or not, never a page's text. The Test
Bot's trace is the exception: it prints the code it wrote and the first 1,500 characters that
code printed, which can be page text. A blended question's comment on Metaculus, which the bot
posts as a private one, has its report beside the panel's.

**Trying it.** `Actions → Test Bot → Run workflow`, with "Who pays" set to `own-key` and the
second forecaster to `blend` or `blend:both`. The run's page shows it under "The second
forecaster". On the bot testing area it posts. With the box for closed questions ticked it works
on FutureEval and MiniBench questions that have closed and haven't resolved, and posts nothing.
Ask for as many of those as you want in one run, because a second run takes the same ones again.
Its answers are then only on that run's page and in its log, so save both. The panel forecasts
them too, on the same key. Never try it on a tournament's open or upcoming questions.
Metaculus's rules for bot makers, as a web search quoted them on 2026-12-17 from two of its
tournament pages ([Q3 2024](https://www.metaculus.com/project/aibq3/),
[Spring 2026](https://www.metaculus.com/aib/2026/spring/)), don't allow changing a bot after a
preview of how it forecasts on those, and suggest not testing on them at all.

**Making it count** is Rob's decision. What Claude proposes to tell him is rule J in
[JUDGING.md](JUDGING.md). In this order:
1. In the Claude Console, a monthly limit of about $350 for the bot's workspace (Setup, step
   9). The Claude calls cost about $70 in a month of 170 questions now, and about $99 in one with
   three MiniBench rounds (240 questions). At $0.74 a question, its cost on Opus 5.6, this
   forecaster adds about $125 and $177, so about $195 and $275 in all. At the limit the whole
   bot stops until the 1st, the panel included.
2. Its trial again on Opus 5.6, small: 10 closed questions in one run of the Test Bot (rule J;
   Claude's proposal). Done on 2026-12-23, and it passed.
3. `AGENT_MODE` to `blend:both`, the kind its trial ran. Until step 4 this changes no forecast,
   and every run's page says that no setup counts it.
4. A pull request with a new setup in `setups.py` that says `agent=True`, and its row in
   [JUDGING.md](JUDGING.md). From the first new question after the merge the bot posts the
   average. Without step 3 the panel's forecast goes out alone, and every run's page says so.
   The setup's text should say that it holds in FutureEval and MiniBench while `AGENT_MODE` is
   on, because the Cup's runs show it too.
   Each later setup has to say `agent=True` as well, or `agent=False` to end the blend (a test
   checks that it says one of them).

To stop it at once, set `AGENT_MODE` to `off`: the next run posts the panel's forecast. The run's
page then says that the setup doesn't match, until a new one with `agent=False` records the stop.
Don't undo step 3's pull request instead: the weekly review would then count its questions under
an older setup.

## Setup

1. **Metaculus token.** Sign up for a human account, then go to Settings → "My Forecasting
   Bots" → "Create a Bot". Add the bot's API key as the repository secret `METACULUS_TOKEN`.
2. **Participant form.** Fill in the Fall 2026 participant form. The first section is
   required; its second section applies for the free LLM credits, which arrive as an
   OpenRouter key.
3. **Model key.** Add the key Metaculus sends as the secret `OPENROUTER_API_KEY`. The
   safest way is below: it prompts for the value, so the key never lands in a file or your
   shell history.

   ```bash
   gh secret set OPENROUTER_API_KEY --repo robcam55/metaculus-bot
   ```

   Without it, `ANTHROPIC_API_KEY` (your own key, billed to you) runs FutureEval and
   MiniBench as it does after the credits (step 9): the pinned tier, `opus-3` without a
   pin, with its key check. With both, your key only takes over when the credits run out,
   or when a run can't read their balance. With neither, a tournament or Test Bot run
   stops at start-up: a red run, with one line naming the missing secret or secrets:
   `ANTHROPIC_API_KEY` where `PAY_WITH` is `own-key`, as the tournament workflow sets it,
   and, since 2026-11-24, both otherwise.
4. **Research (optional but recommended).** Get free AskNews access: make an AskNews account
   with the bot's email, then contact AskNews. Add `ASKNEWS_CLIENT_ID` and `ASKNEWS_SECRET`,
   or `ASKNEWS_API_KEY`.
   - The next run's page lists `asknews/latest` under research sources. Its search counts
     show whether the keys work.
   - Ask AskNews for the monthly quota, how archive searches count against it, and the
     rate limit. Then set `ASKNEWS_STRATEGY` and `ASKNEWS_ARTICLES` (below) to use it.
5. **Test.** Run `Actions → Test Bot → Run workflow`.
   - It forecasts three bot-testing-area questions (one of each type) at MiniBench's tier,
     for about $1 of credit.
   - Check that the forecasts appear on the bot's Metaculus profile.
   - Read the run page's summary for the balance and the measured cost per question,
     split by research, forecasts and parsing.
   - Setting "Who pays" to `own-key` runs it on your own key instead (step 9).
     "How many questions" is empty for `TEST_QUESTIONS`, or 3.
   - The forecaster, researcher and parser inputs try another model in that role for this
     run only (step 10). Empty runs the bot's own.
   - The box for closed questions takes FutureEval and MiniBench questions that have closed and
     haven't resolved, each type in turn and the latest closed first, and posts nothing.
     Never try the bot on a tournament's open or upcoming questions ([why](#second-forecaster)).
6. **Turn it on.** Set the repository variable `BOT_ENABLED` to `true`.
7. **Start the 20-minute clock.** GitHub's own schedule fires only about five times a day.
   The Worker in `trigger/` starts the workflow every 20 minutes instead.
   1. Create a fine-grained GitHub token: GitHub → Settings → Developer settings →
      Personal access tokens → Fine-grained tokens → Generate new token.
      - Name: `metaculus-bot-trigger`.
      - Expiration: after the season, e.g. 2027-01-31.
      - Repository access: only `robcam55/metaculus-bot`.
      - Permissions: Repository permissions → Actions → Read and write. Nothing else.
   2. Deploy the Worker. Wrangler must be signed in to Cloudflare (`npx wrangler login`).

      ```bash
      npx wrangler deploy --config trigger/wrangler.jsonc
      ```

   3. Store the token in the Worker. The command prompts for the value:

      ```bash
      npx wrangler secret put GITHUB_TOKEN --config trigger/wrangler.jsonc
      ```

   Within 20 minutes a "Forecast on new AI tournament questions" run appears in the
   Actions tab, started by `workflow_dispatch`. Cloudflare's dashboard shows each tick
   under the Worker's logs. When the token expires, the runs fall back to the backup clock,
   about every four hours, and within a few hours an issue says the Cloudflare clock
   stopped; make a new token and repeat step 3.
8. **The backup clock's 60-day pause.** GitHub disables a scheduled workflow in a public
   repo after 60 days without a commit, and a disabled workflow refuses every trigger. Only
   the backup clock (`backup_clock.yaml`), the model watch (`model_watch.yaml`) and the
   weekly review have a schedule, so only they can lapse; the Worker keeps starting the tournament workflow either way. GitHub
   emails a week before. The Cloudflare watchdog runs inside the backup clock and lapses
   with it. To keep both, push any commit within 60 days of the last (for this season, one
   after about Nov 8 lasts to Jan 6), or re-enable it afterwards (`Actions → Backup clock →
   Enable workflow`).
9. **Your own key, for when the credits run out (optional).** The bot moves to it once
   Metaculus's credits can't pay for another question (around $2 left), and back to the
   credits when Metaculus tops them up.
   At `opus-3` a question costs about $0.41 on your key, half of it for research (the
   `Spend:` lines of 239 questions, 2026-11-04 to 12-16; the bot's pacing plans on $0.65).
   Those weeks brought about 170 questions a month, or $70. A month with three MiniBench
   rounds brings about 240, or $99. A limit hit mid-month pauses the bot, and every question
   it misses scores zero.
   1. In the Claude Console, create a workspace for the bot (Settings → Workspaces). The
      default workspace can't take a spend limit.
   2. Open the new workspace's limits and set a monthly spend limit: about $350 leaves
      room for a heavy month, with the [second forecaster](#second-forecaster) too.
      That is the cap: Anthropic enforces it, and it resets on the
      1st. At the limit the bot pauses quietly and opens one issue. The organization's own
      monthly cap (its usage tier) and, on a prepaid account, its credit balance can stop
      the key first: check both, or turn on auto-reload.
   3. Create an API key in that workspace (Settings → API keys), then store it. The command
      prompts for the value:

      ```bash
      gh secret set ANTHROPIC_API_KEY --repo robcam55/metaculus-bot
      ```

   4. Test it: `Actions → Test Bot → Run workflow` with "Who pays" set to `own-key`. It
      forecasts three bot-testing-area questions on your key, for about $2. The run
      page's "Your Anthropic key" section shows the spend, and the research table should
      show `anthropic/claude-sonnet-5-6 + web search and fetch` working. The log's `Spend:` lines show
      the research calls' cache reads.

   The Metaculus Cup workflow uses this key too, but only when you run it by hand.
10. **When a new Claude model comes out.** An issue titled "New Claude model to evaluate"
    opens within a day of the release, mentioning you. Nothing switches on its own: two
    releases in a row each rejected a setting the bot sent (Haiku 5.5 the parser's
    temperature, Sonnet 5.5 a way of turning thinking off), and every question that fails
    scores zero. To evaluate it:
    1. **What changed.** Read Anthropic's migration guide and pricing for it: settings it
       rejects, new defaults such as effort, and a new tokenizer, which changes the cost
       of a question.
    2. **Does the bot run on it.** `Actions → Test Bot → Run workflow` with "Who pays" set
       to `own-key` and the new model's id (`anthropic/claude-...`) in the forecaster,
       researcher or parser input. That's three bot-testing-area questions, about $2,
       never tournament questions. The run should go green, the run page should list the
       model under "On trial", and its spend should have a figure (litellm has to know
       the price).
    3. **Is it better.** A newer model's training data runs later, so on a resolved
       question it may already know the answer. Re-forecasting them counts only for ones
       that opened after its training ended, with a check that it doesn't know what
       happened (the Opus 5.6 entry below), and best with a test sealed before the
       outcomes. Look too for evidence gathered before the questions resolved:
       Metaculus's own bots on the new model in FutureEval, if it runs any; benchmarks
       scored on live questions, such as ForecastBench; and the price against any gain.
    4. **Switch.** Change the id in `budget.py` (`OPUS`, `SONNET` or `HAIKU`, and
       `ANTHROPIC_IDS`; `main.py` reads them from there), run the offline checks and the
       Test Bot, and merge, ideally between MiniBench rounds so each round runs on one
       model. Then close the issue; it won't open again.

    An issue titled "Claude model no longer offered" means a model the bot runs is gone
    from your key's list and every call to it fails: switch that one first. Anthropic
    also emails deprecation notices to the account well before a model is retired.
11. **A second model family (optional, on your own OpenRouter key).** Off until you set it
    up. Metaculus's OpenRouter credits are gone for the season, so this is your money.
    1. Create an OpenRouter account and key at openrouter.ai, add credit (its balance is
       the cap), then store the key under its own name. Never put it in
       `OPENROUTER_API_KEY`: the bot reads that as Metaculus's credits.

       ```bash
       gh secret set OPENROUTER_OWN_API_KEY --repo robcam55/metaculus-bot
       ```

    2. Try it: `Actions → Test Bot → Run workflow` with "Who pays" `own-key` and, in
       "Extra forecasters", for example `openrouter/openai/gpt-6.2-sol:2` (two GPT-6.2 Sol
       forecasts) or `openrouter/google/gemini-4-argon:2`. The run page's "Extra
       forecaster" table should show every forecast worked, its notes the OpenRouter spend,
       and each forecaster's line in the posted comment its model.
    3. Turn it on for FutureEval and MiniBench with the repository variable
       `EXTRA_FORECASTERS`, the same comma-separated list (since
       2026-12-23 `openrouter/openai/gpt-6.2-sol:1,openrouter/google/gemini-4-argon:1`). The Metaculus
       Cup doesn't use it. With three Opus forecasts and two extras, yes/no questions take
       the trimmed mean of five; extras never outnumber the bot's own forecasts (one at a
       one-forecast tier). They run at `FORECASTER_EFFORT`, sent as OpenRouter's reasoning
       effort, with a 32,000-token cap a call. At high effort a GPT-6.2 Sol
       forecast costs about $0.02 and a Gemini 4 Argon forecast about $0.15.
    4. Check the weekly scorecard’s paired “Marginal contribution by model” table to see
       what each model added to the panel. “Members and models” still compares individual
       forecasts on categorical questions. An extra that fails (no OpenRouter credit, say) only drops out of that
       question: whether a question goes ahead depends on the bot's own forecasts alone,
       and extras never carry a question by themselves. The run page counts the failures
       and annotates them, and a question that goes out with none of its extras' forecasts
       opens one issue, as does a model that answers nothing in a run while another still
       does (unless all it gave was one answer that couldn't be read). A list set without
       the key turns the extras off with an annotation; on the Test Bot it stops the run.

The Test Bot's `research_tools` input tries a research tool setting on your key for one
run (`basic:5` or `filtered:4`, say) without a repository variable. The Test Bot logs each
research reply's block types, tool inputs and the first 400 characters code printed. Those
logs are public, and with `filtered` that output can be page text.

Other optional repository variables (empty means the default):

| Variable | Default |
|---|---|
| `BUDGET_TIER` | Empty: paced. `opus-5`, `opus-3`, `sonnet-3` or `sonnet-1` pins that tier for both tournaments, on the credits and on your own key after them. `pause` stops all spending, your key's included. The $2 floor always applies. |
| `TEST_QUESTIONS` | 3 (Test Bot only) |
| `AIB_TOURNAMENT_ID` | `33121`, the Fall 2026 FutureEval |
| `MINIBENCH_ID` | The package's current MiniBench (`minibench`) |
| `METACULUS_CUP_ID` | `33108`, the Fall 2026 Cup (personal key only) |
| `PARSER_MODEL` | Claude Haiku 5.5 through the same route. `anthropic/claude-haiku-4-5` brings back the old parser (at temperature 0). |
| `SEARCH_MODEL` | `openrouter/anthropic/claude-sonnet-5.6:online` (OpenRouter route only) |
| `FORECASTER_MODEL` | `anthropic/claude-sonnet-5-6` (Metaculus Cup only; on the credits, and on your own key after them, the tier picks) |
| `EXTRA_FORECASTERS` | Empty: none. OpenRouter models, comma-separated, each with an optional count, that forecast beside the bot's own in FutureEval and MiniBench on your `OPENROUTER_OWN_API_KEY` (Setup, step 11), for example `openrouter/openai/gpt-6.2-sol:1,openrouter/google/gemini-4-argon:1`. At most 5 extra forecasts, and never more than the bot's own. |
| `AGENT_MODE` | Empty: off. `blend` averages in a second forecaster that does its own research, once a setup counts it; with `blend:both` its code can open pages too (see [Second forecaster](#second-forecaster)). Your own Anthropic key only. |
| `RESEARCH_WEB_FETCH` | On (Rob's own key only): research may open two pages a question. `false` turns it off, leaving web search alone. |
| `RESEARCH_TOOLS` | `direct:5` (Rob's own key only): Sonnet 5.6 calls web search and fetch directly, up to five searches a question. Written mode:searches, 1 to 6. `basic:N` uses the older tool versions. `filtered:N` uses dynamic filtering; `filtered:4` is the setup before 2026-11-04, the one that lost results. A mistyped value stops the run at startup. |
| `RESEARCH_TOOL_NOTE` | On (Rob's own key only): research gets a short note with its allowance and order. `false` removes it. `filtered` never sends one. |
| `FORECASTER_EFFORT` | `high` (Anthropic's own API, and the extra forecasters as OpenRouter's reasoning effort). `low` or `medium` sets that level; `default` sends none, which is `medium` on Opus 5.6 and Sonnet 5.6. |
| `PREDICTIONS_PER_REPORT` | 5 (Metaculus Cup only) |
| `ASKNEWS_STRATEGY` | `latest`: one latest-news search per question, covering the past day or two. `archive` searches the AskNews archive (about two months) instead; `both` does both, 12 seconds apart. Archive searches may count as several calls against AskNews's quota: confirm with AskNews first. |
| `ASKNEWS_ARTICLES` | 8 articles per AskNews search |
| `RESEARCH_REPORTS` | 1 (Metaculus Cup only). Setting it to 2 with `PREDICTIONS_PER_REPORT=3` gives six predictions over two independent searches, for about 35–45% more cost. |

## Why it's built this way

The main architectural choices and the reasons behind them. Each links to where it was decided; ones marked *inferred* were never written down, so the reason given is the likely one, not a recorded one. When a new architectural decision is made, add it here. Links into rc_trader go to a private repo.

- **Metaculus's template and its `forecasting-tools` package, in Python.** The package fetches questions, parses and posts forecasts, and picks up each season's fixes with a version bump. The bot's own code is then only research, prompts, aggregation and spending. — [rc_trader's 2026-09-23 audit](https://github.com/robcam55/rc_trader/blob/main/docs/audit/2026-09-23-AUDIT.md) (§8: D-14, and Rob's choice of a repo built from the template, approved 2026-09-23); the reason is *inferred*
- **GitHub Actions every 20 minutes, started by a Cloudflare Worker, from a public repo, with no storage of its own.**
  - **Why 20 minutes.** FutureEval questions open at random hours, up to five at a time, and each stays open for 1.5 hours (3 for now). rc_trader's nightly job can't serve that.
  - **Why Cloudflare starts the runs.**
    - GitHub fired this repo's 20-minute schedule only about five times a day: 45 runs between Sep 23 and Oct 2, a median of 5 hours apart. That would miss roughly half the questions.
    - A Worker's cron trigger is a reliable clock that needs no server, and its token can touch only this repo's Actions.
    - Rob chose it over a workflow that re-triggers itself, which needs no token but keeps a GitHub runner busy around the clock.
  - **What persists.** The encrypted s6 submission log above supports the weekly review. Since 2026-11-04, the last 12 research outcomes, 0s and 1s with no question text, sit in the Actions cache so the research watch can see across runs. Since [#20](https://github.com/robcam55/metaculus-bot/pull/20) (2026-11-09 00:10 UTC) the same file also keeps the page URLs of up to 200 questions that waited once for web research. Losing it only shortens the window and lets a question wait a second time.
  - **Why off by default.** Runs the clocks start stay off until `BOT_ENABLED`, so they can't fail every 20 minutes before the secrets exist.
  - **Why the backup clock is a workflow of its own.** GitHub disables a scheduled workflow in a public repo after 60 days without a commit, and the disable refuses every trigger, `workflow_dispatch` included. With the backup schedule inside the tournament workflow, that pause (about Dec 23 from the Oct 24 commit, two weeks before the season ends) would have stopped the Worker's runs too. The tournament workflow now has no schedule; only the backup can lapse.
  - **Why a watchdog.** When GitHub turns the Worker away, the error shows only in Cloudflare's logs and the bot drops to the backup clock, every four hours or so, missing a third to two thirds of FutureEval questions with every run green. `clock_watchdog.py` opens an issue when no Worker run is under two hours old.

  — [rc_trader's 2026-09-23 audit](https://github.com/robcam55/rc_trader/blob/main/docs/audit/2026-09-23-AUDIT.md) (§8, Rob's hosting choice, 2026-09-23). The Cloudflare clock is Rob's choice of 2026-10-02, built in [#3](https://github.com/robcam55/metaculus-bot/pull/3). The question windows are from [Metaculus's resources page](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/), and the `BOT_ENABLED` gate from [the workflow](.github/workflows/run_bot_on_tournament.yaml). No storage is *inferred*. The backup clock's own workflow and the watchdog came from Claude's health review of 2026-10-28, with Rob's go-ahead that day, in [#13](https://github.com/robcam55/metaculus-bot/pull/13). The Actions cache exception was Claude's proposal, which Rob ratified on 2026-11-04; see the 2026-11-04 entry. Keeping the waited questions' URLs in the same file was Claude's choice in [#20](https://github.com/robcam55/metaculus-bot/pull/20), which Rob ratified in chat on 2026-11-08 ("Ratified, all five"); see the 2026-11-08 entry on the wait.
- **Claude models: Opus 5.6 on Metaculus's credits and on Rob's key after them, Sonnet 5.6 on the Cup's personal key; Sonnet 5.6 searches and Haiku 5.5 parses.** Opus 5.5 forecast until s8 and Sonnet 5.5 searched until s9 (their entries below). The bot is the external check on rc_trader's forecasting engine, which runs on Claude, and Metaculus's credits cover Anthropic models. — [rc_trader's 2026-09-23 audit](https://github.com/robcam55/rc_trader/blob/main/docs/audit/2026-09-23-AUDIT.md) (§8, D-14: "upgrade it as the §4 engine lands"). The switch to Opus 5.5 was Claude's, in [f4dfc32](https://github.com/robcam55/metaculus-bot/commit/f4dfc32), and Rob's credit application of 2026-09-24 described it. Sonnet 5.5 (same price as Sonnet 5) and Haiku 5.5 (a tenth of Haiku 4.5's price) replaced Sonnet 5 and Haiku 4.5 on 2026-10-28, at Rob's request to run the newest version of each model, in [#13](https://github.com/robcam55/metaculus-bot/pull/13). Opus 5.5 was already the newest Opus. Claude Fable 5.1, a tier above Opus at 2.5 times its price, was left as Rob's call.
- **Metaculus's credits pay first, and never for the Metaculus Cup.**
  - **Cup on a personal key.** Metaculus gives the credits for FutureEval and MiniBench only, so the Cup, and any experiment run there, needs a personal key.
  - **Credits before a personal key.** The personal key was meant as a stopgap until the credits arrived, so when both are set the credits win.

  — Metaculus's funding email to Rob (2026-09-27, not public); proposed by Claude in [#1](https://github.com/robcam55/metaculus-bot/pull/1), not yet ratified
- **Paced spending of incremental credits (`budget.py`).**
  - **The problem.** Metaculus seeds about $100 and adds more only after above-average MiniBench results, which take weeks to resolve. A fixed setup either runs dry before more arrives, leaving the bot dark while its results are judged, or underspends once it does. Before any measurement, five Opus forecasts a question looked like two to three weeks of credit; at the first measured costs it is closer to five.
  - **The rule.** Each run buys the richest tier the balance covers for four weeks of expected volume, with MiniBench (which decides the funding) never below FutureEval.
  - **The promise it keeps.** The credit application promised a fallback to Sonnet 5 if credits ran short; pacing makes that fallback automatic.
  - **Awaiting Rob's ratification.** The tiers, the four-week horizon and MiniBench's priority are Claude's proposal.
  - **Estimates kept below measured costs.** On 2026-10-05 MiniBench questions cost $0.68 at `opus-5` and $0.45 at `opus-3` (40 questions, by the settled balance), against estimates of $0.40 and $0.30, so the pacer holds richer tiers than four weeks of credit would buy. Rob chose on 2026-10-06 to keep the estimates and tiers: he expects Metaculus to add credit after the early MiniBench results, and would fund the bot himself otherwise. In place of lowering the tiers sooner, the last week of credit runs at `sonnet-1` when no tier is pinned.
  - **Pinned to Opus since 2026-10-07 (D-21).** `BUDGET_TIER=opus-3` holds both tournaments on three Opus forecasts. Web search is about 70% of a question's cost, so Sonnet 5 would save only $0.03 to $0.06 a question, and MiniBench decides the top-ups. While pinned, neither the ladder nor the `sonnet-1` last week applies; the $2 floor does.

  — Metaculus's funding email to Rob (2026-09-27, not public); proposed in [#1](https://github.com/robcam55/metaculus-bot/pull/1), not yet ratified. The pin is [rc_trader's D-21](https://github.com/robcam55/rc_trader/blob/main/docs/audit/2026-10-06-DECISIONS.md), approved by Rob on 2026-10-06 and set by him on 2026-10-07.
- **Spend measured call by call, from OpenRouter's own figures (`spend.py`).**
  - **Why not the package's cost tracking.** `forecasting-tools` prices each response from litellm's price list. That list never carried web-search fees, so it ran about 12% below the balance, and on 2026-10-09 it dropped OpenRouter's models: every run page since read $0.00 while the balance kept falling.
  - **Why both of OpenRouter's figures.** OpenRouter's billed `cost` read $0.00 on all 99 calls the logs show it for (2026-10-05 to 10-09), while the balance kept falling, so Metaculus's credits look like bring-your-own-key: the provider bills the call and OpenRouter adds its fee. A call's cost is both together. That reading is *inferred* from the logs; each run page counts which figure every call's cost came from, so the first runs confirm or refute it.
  - **Why per question and part of the work.** Research, forecasts and parsing cost very different amounts, and the decisions on tiers and research sources turn on the split.
  - **On Rob's own key.** Anthropic's API returns no cost, so each call is priced as its tokens at litellm's prices plus $0.01 a web search. litellm 1.80.10's own figure for a response leaves the searches out, about 10% of a question's cost. If litellm can't price the model, OpenRouter's list prices stand in. Tokens read from or written to the prompt cache are priced at their own rates (a tenth of the input price to read on Sonnet 5, 1.25 times to write), since the research call caches its search rounds (2026-10-28); pricing them as ordinary input had overstated a cached call by half.
  - **The stop reason on every line (2026-11-24).** A forecaster's reply that is cut at the token cap is parsed as if it were complete, and nothing said so: only a research call that used the web tools printed its stop reason (why the model stopped writing: `stop` when it finished, `length` at the cap). Every `Spend:` line for a reply now carries it (the line for a call that raised has no reply to read), read from the reply the bot already has, at no extra call. It is printed only: no guard, no alert, and parsing is unchanged. Whether a forecaster's reply has ever been cut is not known, because until now the log could not show it; a guard is to be built only if one is seen.

  — Rob's go-ahead of 2026-10-12 for measurement only, built in [#7](https://github.com/robcam55/metaculus-bot/pull/7). Pricing Rob's key as tokens plus searches is Claude's fix in [#8](https://github.com/robcam55/metaculus-bot/pull/8), found by the 2026-10-15 review; not otherwise ratified. The stop reason is from card 5 of the [design review](https://claude.ai/artifact/S74Ts4ARAnva1rCqqYopcZ) ("Print the stop reason on each forecast's spend line; build a guard only if one is ever seen"), which Rob approved in chat on 2026-11-24 ("Yes, fix them"). Printing it on every line (parsing and summary too, not only forecasts) and "-" for a response that gives none were Claude's choices; not otherwise ratified.
- **Rob's own Anthropic key after the credits, capped by a workspace spend limit.**
  - **Why.** At the measured costs Metaculus's first $100 runs out around the end of October, and the season runs to Jan 6. Without more credit the bot would sit dark for about nine weeks. On 2026-10-06 Rob said he would fund the bot himself if Metaculus didn't.
  - **How.** Once the credits can't pay for another question above the $2 reserve and `ANTHROPIC_API_KEY` is set, both tournaments run on Rob's key at the pinned tier (`opus-3` without a pin), with the same two research sources: Sonnet 5 calls Anthropic's web search tool where the credits use OpenRouter's `:online`. Until 2026-11-23 a top-up moved the bot back onto the credits at the next run; the next entry changes that.
  - **Why "can't pay for another question", not "under $2".** The run cap spends only while the balance above $2 covers a question, so a balance can come to rest above $2 (up to $2.65 at `opus-3`) and stay there. The first version switched only under $2, so the bot would have sat idle in that band, on neither key, until a top-up. A pre-launch review caught this on 2026-10-15. The same review moved the run cap from the pacing estimates to measured costs, because capping at $0.30 a question let a burst plan about twice what lay above the reserve, so OpenRouter could refuse the key mid-question. The pacing estimates themselves are unchanged (Rob's choice of 2026-10-06).
  - **The cap lives at Anthropic.** A plain key can't read what its workspace has spent, and the bot keeps no spend record of its own, so the cap is the workspace's monthly spend limit in the Claude Console. Anthropic enforces it, and it can't drift the way a count the bot kept itself could. One tiny request before the first question of a run tells a key at its limit, or a rejected one, from a working one. The bot then pauses quietly and opens one issue, without spending AskNews calls or research.

  — Rob's choice of option (b) in chat on 2026-10-11, after Claude's status review that day. The design (the tier, Anthropic's web search, the cap as a workspace spend limit, the key check) is Claude's, in [#6](https://github.com/robcam55/metaculus-bot/pull/6). The "can't pay for another question" rule and the measured run cap are Claude's, in [#8](https://github.com/robcam55/metaculus-bot/pull/8). None of it is otherwise ratified.
- **Tournament runs pinned to Rob's key; a top-up is used only on purpose (2026-11-23).** The credits ran out on 2026-10-25, and every forecasting change since (high effort, the direct research tools, the research watch, the empty-report wait) was built and watched on Rob's key. The credits route differs: OpenRouter's `:online` search in place of Anthropic's tools, no effort setting, no reply cap, and no research watch. Without a pin, a top-up would have moved the next run, 20 minutes later, onto a combination that has never forecast a tournament question, and the scorecard's by-setup rows would have mixed two methods under one name. On 2026-11-09 the donated balance stood at $2.59, and credits pay again from about $2.66.
  - **How.** `PAY_WITH: own-key` is written into the tournament workflow, not read from a variable, so a mistyped setting can't stop the runs and a change of route is a pull request. Each run still reads the credits' balance and shows it on the run page. Once the balance is back above $15, one issue per credit limit says a top-up arrived.
  - **Going back to the credits.** Try the route first with a Test Bot run (`pay_with` set to `credits`), then change the workflow line by pull request and add a setup to `setups.py`, since the route changes research and effort. Which route scores better is not known: the first setup's score was earned on the credits, under older prompts and research.
  - **What it costs.** Nothing while Rob's key is paying anyway. After a top-up, each question keeps costing his key about $0.45 until he switches.

  — Rob's choice of 2026-11-23 in chat ("All recommended"), option A of decision 1 on the [design review](https://claude.ai/artifact/S74Ts4ARAnva1rCqqYopcZ), which put the pin to him. It changes two earlier entries: credits pay first when both keys are set (never ratified) and a top-up applies at the next run. Writing the value into the workflow, the top-up issue and its $15 line were Claude's design choices; not otherwise ratified.
- **Alerts as GitHub issues, one per event.** The bot runs every 20 minutes, so a run that fails to get attention would email Rob every 20 minutes until fixed. Instead `alerts.py` opens one issue, mentioning the owner, the first time the credits fall below $15, when they run out, when Rob's key hits its spend limit or is rejected, and when 6 of the last 12 research reports are degraded (titled by ISO week). The weekly review opens one when a tournament question closed without a forecast (also titled by ISO week). An issue with the same title, open or closed, stops a repeat. Titles carry the credit limit, or the month for Rob's key, so a new limit or month alerts again. Each of the two workflows' tokens gets `issues: write` for this and nothing more.
  - **Rob's key's alerts, and the stopped clock's, count only while open.** After he raises a limit or replaces a key and closes the issue, a second stop the same month would otherwise stay silent, the bot paused with every run green.
  - **Read twice before opening.** On 2026-10-22 one list read in about 590 came back without the existing issue, and #10 duplicated #9.
  - **Two failures that told no one (2026-11-24).** The 2026-11-12 [design review](https://claude.ai/artifact/S74Ts4ARAnva1rCqqYopcZ) found two faults that would have shown only as an annotation on a green run or a wrongly worded red run. Neither had happened in the records it read: every one of 144 resolved questions had its comment. Each now opens an issue. Both only tell: a failure inside the new code is caught and logged, and no forecast, retry or skip changes. The extra forecasters' issue opens after every forecast of the run is posted. A comment's issue opens at the end of its own pass, so in a run with two passes it holds the second pass back by a few seconds (two reads of the issue list three seconds apart, then one post) for each comment lost in the first.
    - **The extra forecasters gone quiet.** If OpenRouter refuses Rob's key, or the extra models' ids stop being served, questions post on the Claude forecasts alone, the run stays green, and the scorecard's paired rows for the other models (rule D) stop growing. A question that goes out with none of its extra forecasters' forecasts now opens one issue, which names each model and its error type, never a key. Until s7 one model that stopped answering while another still did opened nothing and showed only in the annotation and the run page's table; the 2026-12-17 entry says what it opens now. The issue is titled by month and counts only while open, like those for Rob's key: the cause is his to fix, and a repeat after he closes it is news.
    - **A forecast without its comment.** `forecasting-tools` posts the forecast and then the comment, as two requests. If the comment still fails after the package's three retries, the question now counts as forecast, so no later run adds the comment, and Metaculus requires comments for prizes (how it treats one missing comment isn't known). The run was already red, but it called the question failed while its forecast stood. Now one issue per question names it, and the run's log holds the comment's full text, so Rob can add it by hand. The bot retries nothing itself and skips the same questions as before: the review's card asked only for an alert. Its reports left a later retry of the comment to Rob, because that means storing the comment's text between runs, and advised against any cap on attempts.

  — Rob approved a low-credit warning in chat on 2026-10-11. Claude proposed failing the run; the issue form replaced that on finding the email stream it would cause, in [#6](https://github.com/robcam55/metaculus-bot/pull/6); not otherwise ratified. The open-only rule and the second read are from Claude's 2026-10-28 health review, with Rob's go-ahead that day, in [#13](https://github.com/robcam55/metaculus-bot/pull/13). The research alert was Claude's proposal, which Rob ratified on 2026-11-04; see the 2026-11-04 entry. The two alerts of 2026-11-24 are from card 5 ("Small defects, none seen on record") of the [design review](https://claude.ai/artifact/S74Ts4ARAnva1rCqqYopcZ), which asked for one alert when the outside models vanish and a small alert for a comment that fails; Rob answered "Yes, fix them" in chat on 2026-11-24 to that card's defects. The details were Claude's design choices; not otherwise ratified: alerting per question that went out with none of its extras' forecasts (not per model, as the review's reports proposed, or per failed call), and only for questions whose forecast went through; the monthly title and counting that issue only while open; one issue per question for a missing comment, open or closed, opened at the end of its pass; writing the comment's text to the run's log; linking the run in both issues; a line on the run page for each; and watching the comment through a subclass of the package's client that raises the same error as before.
- **Missed questions listed weekly (2026-11-08).** A question the bot never forecasts scores nothing, which a bad forecast rarely does. One bot maker reported losing about 150 points to 10 missed questions, as much as a whole rank band in the Fall 2026 standings. Neither of the bot's watches notices a single miss. The clock watchdog looks for gaps of hours, and the research watch looks only at research that ran. A question can still be missed in several ways: it closes while waiting for research, it sits behind a full run, its forecast fails, or it falls in a gap between runs.
  - **What it does.** It reads the closed and resolved questions of both tournaments that opened in the last 30 days, with the bot's token, and lists those that closed in the last 8 days without a forecast. A week plus a day covers a late Monday. A status that doesn't come back counts as unknown, not missed. A read that hits 1,000 questions says it may be incomplete.
  - **Where it reports.** In the weekly review, beside the scorecard, and as one issue for each week that has a miss. The review workflow gains `issues: write` for that issue. It still only reads from Metaculus, and a failure here never fails the review.
  - **Daily as well (2026-11-23).** The Monday review was the only place a stop with green runs would show: a switch left off, a pause, a stale tournament id. Up to a week of questions could pass first. The same check now also runs once a day, as the last step of the model-watch workflow, which already ran daily; a new workflow would have been one more schedule to lapse. In the review the check now runs even when the review step itself failed.
  - **A dead check must not look clean.** In the daily run a check that can't run turns the run red. The page says how many questions each tournament's list returned, so an empty list can't pass for "none missed". `missed_days`, an input for a hand run, reads a wider window and only lists; it is how the check is shown a miss it should already know about.
  - **One issue per miss.** An issue is titled by the week the questions closed in, not the week of the run, so the daily run and the review announce a miss once between them.

  — Rob's go-ahead of 2026-11-08 ("All recommended") to the missed-question check on the [next-steps page](https://claude.ai/artifact/7Lazv9L3zN6bP3sif7z3xi). The 8-day window, the issue, and counting unknown status apart were Claude's choices, which Rob ratified in chat on 2026-11-08 ("Merged, all ratified"). Reading only questions that opened in the last 30 days, and the 1,000-question read limit, were also Claude's. They were put to him separately, and he ratified them the same evening ("Ratified, all five"). Running it daily as well was decision 3 of the [design review](https://claude.ai/artifact/S74Ts4ARAnva1rCqqYopcZ), option A, which Rob chose in chat on 2026-11-23 ("All recommended"); it changes the weekly-only rule above. That page put the daily step in the model-watch workflow and running the Monday step after a failed review to him. Turning the daily run red when the check can't run, titling issues by the closing week, the questions-read line and the hand-run window were Claude's design choices; not otherwise ratified.
- **Two independent research sources, several forecasts, a trimmed mean.**
  - **Two sources.** Search luck drove most of the night-to-night noise in rc_trader's own forecasts. So each question gets AskNews latest news and Sonnet 5.6 with native web search, and if one source fails, the other still feeds the forecast.
  - **One AskNews call by default.** AskNews's free tier allows 1,000 calls a month, so it gets one latest-news call per question. `ASKNEWS_STRATEGY` and `ASKNEWS_ARTICLES` raise that without a code change once AskNews confirms its quota.
  - **A trimmed mean.** Several forecasts from one report are combined with a trimmed mean, which beat the median in Halawi et al. (2024).

  - **No blind forecasts.** When every research source fails, the question waits for the next run rather than being forecast from the model's memory. A missed question adds nothing to the score, while a blind forecast on a question about current events can take points away. A question closing within 45 minutes gets no further try, so it is forecast without research and the forecasters are told so. A question that waits turns the run red, so a source that keeps failing gets noticed. (The wait for empty web research, from 2026-11-08, leaves it green; see that entry.)

  — the noise finding from [rc_trader's 2026-09-23 audit](https://github.com/robcam55/rc_trader/blob/main/docs/audit/2026-09-23-AUDIT.md) (§2.4 and §4). The design was Claude's, in [de2f36f](https://github.com/robcam55/metaculus-bot/commit/de2f36f) and [e0fac54](https://github.com/robcam55/metaculus-bot/commit/e0fac54), and Rob's credit application of 2026-09-24 described it; not otherwise ratified. No blind forecasts, the AskNews settings and the run-page report were Claude's proposals, which Rob approved on 2026-10-04.
- **Workflow actions pinned to commit SHAs, not version tags.** Every run carries the bot's API keys, including Rob's paid Anthropic, OpenAI and OpenRouter keys, and runs start every 20 minutes. A tag such as `@v1` can be moved to new code by the action's owner, or by anyone who takes over the owner's GitHub account. The OVHcloud CLI and LiteLLM 1.107.0 compromises of October 2026 both started that way. A commit SHA can't be moved. Each pin names its version in a comment, so an upgrade is a deliberate edit.

  — Rob, 2026-10-23 ("Yes — pin the third-party GitHub Actions to commit SHAs"), after Claude's Black October audit of 2026-10-22
- **Poetry and its own packages pinned by hash (2026-11-24).** `poetry.lock` pins every package the bot runs on, each with hashes (a hash is a fingerprint of a file's contents). It does not cover Poetry itself, the tool that installs those packages and then starts the step that holds the keys (`poetry run`). Until this change an action, `snok/install-poetry`, pinned to a commit and to Poetry 2.5.1, ran Poetry's installer in every job, and the 50 packages Poetry itself needs came at whatever versions the installer picked in that job, with no hash check on record. A bad release of any one of them would have run in the job with every key at the next run, 20 minutes later, the same path the entry above closes for actions. A [design review](https://claude.ai/artifact/S74Ts4ARAnva1rCqqYopcZ) of 2026-11-12 found it. Where that action gets the installer script from was not read; that it downloads it in each job is *inferred* from the installer's banner in the run logs the review read.
  - **How.** `.github/poetry-requirements.txt` lists Poetry 2.5.1 and those 50 packages as the servers need them (Linux, Python 3.11), each at one version with the hashes of its files. Every workflow installs Poetry from it with `pip install --require-hashes`: pip then refuses a file whose hash isn't listed, and stops if Poetry needs a package the list lacks. `poetry install` from `poetry.lock` and every `poetry run` step are unchanged, and the three settings the action set are set by the same step. No workflow uses a third-party action now.
  - **Nothing under two weeks old.** The file holds only releases uploaded before 2026-11-10. A hash proves a file is the one that was pinned, not that the release was good. On the day the file was made, 11 of the 51 packages had a release less than two weeks old, nine of them less than five days old and one from that day.
  - **Regenerating.** `python .github/pin_poetry.py 2.5.1` rewrites the file from releases at least 14 days old; add a date (`2026-11-10`) to get these exact pins and hashes again (the file's first lines also carry the day it was written and pip's version). It needs a Python with pip 26 or later, reads PyPI and installs nothing. It is a script because plain pip, run on Windows, lists the packages Windows needs and leaves out five that Linux needs. To move Poetry, run it with the new version, change the version in `tests/check_rc_bot.py`, and let the pull request's own check run prove the install before any forecasting run uses it. The file fits Python 3.11 on Linux only: a change of Python version in the workflows needs the script changed and the file made again.
  - **What stays open.** `crontab` 1.0.5, which AskNews needs, is the one locked package published only as source, so every job builds it during `poetry install`. The lock pins its source by hash. The build tool Poetry fetches for it is not pinned; that the tool is setuptools is *inferred* from a path in the run logs the review read. No workflow line can pin it: that takes a change to `pyproject.toml` or the lock. pip itself is the copy that comes with the runner's Python. Poetry still starts the steps that hold the keys; starting them with `.venv/bin/python` would take it out of those steps, and is not done. Nothing remakes the file on its own: a fix to one of Poetry's packages reaches the jobs only when someone runs the script, and when to do that is not set.

  — Rob's go-ahead of 2026-11-24 in chat ("Yes, fix them") to card 5 ("Small defects, none seen on record") of the [design review](https://claude.ai/artifact/S74Ts4ARAnva1rCqqYopcZ), which named the unpinned installer and said it sat outside his pin rule; fixing it extends the 2026-10-23 rule above from actions to Poetry's own packages. The card named the defect, not the fix. Replacing the action with pip and a hashed file came from the review's skeptic report. Installing into the runner's Python, keeping the settings with `poetry config`, the file's name and place, listing the hash of every file a Linux server could pick for a version, refusing source builds in that step (`--only-binary=:all:` on the install line), the two-week rule and the generating script were Claude's choices. None of these is otherwise ratified.
- **Forecasts at high effort on Rob's key.** Opus 5.5 thinks at `medium` when no effort is sent, one level below Opus 5's default, and the bot sent none. In Metaculus's Spring 2026 analysis, high-effort versions beat their standard-effort twins in 8 of 8 model pairs, but most of those pairs compared no thinking with thinking, so the step from `medium` to `high` on a model that always thinks is smaller and unproven. The three forecasts were about $0.15 of a question's $0.60 to $0.65 at `medium`; the extra thinking's cost is unmeasured until the first own-key runs at `high` (their `Spend:` lines show it). `FORECASTER_EFFORT` sets it back without a code change. On the credits route (OpenRouter) no effort is sent yet.

  — Claude's proposal in the 2026-10-28 health review; Rob's go-ahead that day in chat ("move forward with all of your recommended enhancements that are within the rules of the competition"), built in [#13](https://github.com/robcam55/metaculus-bot/pull/13).
- **Guards for forecasting-tools 0.2.92, and a numeric mixture (`forecast_guards.py`).**
  - **Why guards.** Offline, one forecaster's answer could sink a whole question after its research was paid for, or freeze the run: numeric percentiles repeated at an open lower bound, and confident multiple-choice answers with several 0% options. Neither had happened live by 2026-10-28; each would have cost a question every time it did. 0.3.5 fixes the freeze but not the failed aggregation, and moving the lock mid-season was judged riskier than the bot-side guards.
  - **Why a mixture.** Language models' numeric ranges run too narrow: nominal 90% intervals cover about 79% of outcomes at best (QuantSightBench, 2026). The package's pointwise median keeps one forecast's width; the mean CDF widens exactly where the forecasts disagree, and under the log score the plain mean never scores below their average. On the 3 resolved numeric and discrete questions with every forecaster's percentiles on 2026-10-28, it beat the median on all 3, by 0.03 nats on average, too few to show anything. A forecast whose 10th-to-90th range lies clear of the median curve's (since s7, by more than half that range's width) is left out first, so that a misread unit doesn't take its share of the mass; ordinary disagreement stays in. It doesn't catch every one: an answer far too small can land in a single bin, where the limit on a bin's probability spreads the rest over the whole range, and it no longer looks far off. One such answer left in among five costs at most about 11 points. Conditional questions' numeric legs still use the package's median (the bot tournaments ask none).
  - **Short number answers: a warning line only (2026-11-24).** The prompts ask each forecaster for six percentiles, from the 10th to the 90th. The package accepts any two, and builds each tail from the outermost one stated: an answer that stops at the 80th percentile puts 10% beyond an open upper bound where a complete one puts 5%, and one that stops at the 40th puts 30% (with s7's tails about half of each when the bound is far off: 5%, 2.5% and 15%). The [design review](https://claude.ai/artifact/S74Ts4ARAnva1rCqqYopcZ) of 2026-11-12 found no such answer in 141 Opus number forecasts and had nothing on file for the two outside models. A count on 2026-11-24, from the review data saved that day (runs from 2026-10-05 to 2026-11-03), found none in 328 forecasts on number questions, 35 each from the two outside models. Now, when a number or date answer's lowest stated level is above 10, or its highest is below 90, the run log gets one warning line (`Numeric mixture: 1 short forecast(s) for <question>, handled as before`) with its lowest and highest stated level. Nothing that is posted changes: no answer is left out for being short, so the question's forecast is exactly what it was before. The levels in between are not checked, so an answer given as 5, 25, 50, 75 and 95 is complete.
    - **Why only a line.** The review's card said to fail the one forecast. Tried offline in that form, two short answers among the bot's own three failed the whole question, which posts today. A second form was built in [#31](https://github.com/robcam55/metaculus-bot/pull/31) and checked by Claude's skeptic reviews: leave the short answer out where the forecasts are combined, while more than half of the answers are complete. It could not cost a question its forecast, but it changed how forecasts are combined, for a fault never seen, and it let the extras' share of a post grow. The line makes the first short answer visible; a guard can be built from that pull request's earlier commits if one ever arrives.
    - **What the line does not do.** It can't name the model, because the mixture sees only the distributions; the posted comment shows whose list was short. Nothing counts the lines or opens an issue, so one is seen only by someone reading the run log. A question with a single forecast, and a conditional question's numeric legs, don't go through the mixture and get no line.

  — Claude's 2026-10-28 health review (each failure reproduced offline and confirmed by two skeptic reviewers); Rob's go-ahead that day, built in [#13](https://github.com/robcam55/metaculus-bot/pull/13). Short number answers were an item on card 5 ("Small defects, none seen on record") of the [design review](https://claude.ai/artifact/S74Ts4ARAnva1rCqqYopcZ): "Fail that one forecast when the stated levels do not span 10 to 90". Rob approved fixing that card's defects in chat on 2026-11-24 ("Yes, fix them"), and later that day, asked "Cut #31 down to a warning line only?", answered "Warn only". Reading "span 10 to 90" as a lowest level of 10 or less and a highest of 90 or more, and the line's wording and place (at the mixture, at warning level) were Claude's choices; not otherwise ratified. The reasons under "Why only a line" are Claude's, from #31's reviews; Rob gave none with "Warn only". Built in [#31](https://github.com/robcam55/metaculus-bot/pull/31).
- **Research asks for the resolution source and published forecasts.** In Metaculus's Spring 2026 bot survey, checking similar questions or markets (r=+0.34) and reading sources directly (r=+0.33) were the research habits most associated with better scores, while the choice of search provider made no clear difference. The tournament's rules allow "publicly available forecasts on questions found on other platforms or on Metaculus itself". The evidence is correlational.

  — Claude's 2026-10-28 health review; Rob's go-ahead that day, built in [#13](https://github.com/robcam55/metaculus-bot/pull/13).
- **Rob's key also when the credits' balance can't be read, or there's no OpenRouter key.** Once the credits ran out (2026-10-25), an unreadable balance sent a run back onto them, uncapped, where every question would fail. Paying with Rob's key for that run costs at most one run's questions while credits remain. Without any OpenRouter key, FutureEval and MiniBench used to fall through to the Metaculus Cup's unpaced Sonnet 5 × 5, ignoring `BUDGET_TIER=pause`.
- **No model key stops the run at start-up (2026-11-24).** The bot has two model keys: `OPENROUTER_API_KEY` (Metaculus's credits) and `ANTHROPIC_API_KEY` (Rob's own). With neither set, a tournament or Test Bot run used to go on with the default models of the `forecasting-tools` package: GPT-4o through Metaculus's own model proxy, or on an `OPENAI_API_KEY` if one was set, five forecasts a question, with no pacing and no key check. Whether that proxy would serve this account was never established, so either every question failed or forecasts were posted from a model nobody chose. It was never seen in the records: it needs both secrets empty at once, which is likeliest while keys are being moved or rotated. Now such a run stops before it reads a question, with one line naming the two variables, and the run is red.
  - **Which runs stop.** Only a tournament or Test Bot run with both keys missing or empty. An `OPENAI_API_KEY` alone doesn't count, because no route of the bot uses it. One missing key is as before: without the OpenRouter key Rob's key pays, and without Rob's key the credits pay. The two stops that already existed keep their own messages: the Cup without Rob's key, and `PAY_WITH=own-key` without it. The tournament workflow sets `PAY_WITH: own-key`, so its runs already stopped there. The new stop covers a Test Bot run on `credits`, a local run, and the tournament runs if that line ever goes back to the credits.
  - **Why red, with no issue.** A green run that forecast nothing would hide the fault. The other start-up stops (a mistyped setting, `PAY_WITH=own-key` without the key) are red with no issue as well. The cost is the one the alerts entry gives: a red run emails Rob each time until a key is back.

  — Card 5 ("Small defects, none seen on record") of the [design review](https://claude.ai/artifact/S74Ts4ARAnva1rCqqYopcZ) of 2026-11-12, which listed a run with no model key going on with the package's default models, and a short stop at start-up as the fix. Rob's go-ahead of 2026-11-24 in chat ("Yes, fix them") to fixing that card's defects. Not counting an OpenAI key, leaving the one-key cases and the two earlier stops as they were, the red run with no issue, the message's wording, and taking the sentence "The bot will fall back to the Metaculus LLM proxy" out of the start-up warning were Claude's choices; not otherwise ratified.
- **A second model family on Rob's own OpenRouter key (2026-10-30, off until set up).** Rob asked whether models outside the Claude family, Gemini 4 Argon in particular, could help.
  - **Evidence.** In Metaculus's same-setup house bots, OpenAI's reasoning models led most seasons and no Claude model ever did: GPT-5.1-high scored 11.3 against Claude Sonnet 4.5-high's 8.9 in Spring 2026, with overlapping intervals. In the Spring 2026 survey, using GPT-5.4 as the final model was the strongest single marker of score (r=+0.42), and Opus about zero; that is correlational. On ForecastBench today, GPT-6.1 Sol and Opus 5.5 are level (62.3 and 62.5). nostreambot found no gain from mixing vendors at three members. Gemini 4 Argon has no forecasting record yet; Metaculus added a house bot for it on Oct 15.
  - **Choice.** Extra members beside the three Opus forecasts, not a switch: a hedge on the model choice and less alike errors, worth perhaps +1 a question, not a step change. With five members the yes/no aggregate is the trimmed mean; a three-member mix was avoided, because the median mutes the odd member out. Each forecast names its model, so the scorecard can compare members paired on the same questions.
  - **Mechanics.** The key is `OPENROUTER_OWN_API_KEY`, never `OPENROUTER_API_KEY` (llm_route reads that as Metaculus's credits). Effort goes as OpenRouter's own `reasoning` setting, because litellm 1.80.10 refuses `reasoning_effort` for models it doesn't know to reason, Gemini 4 Argon among them. The extras' spend is kept off the Anthropic key's figures and shown on its own. The package's bar of half the forecasts succeeding counts the bot's own forecasts only, so an OpenRouter outage can't fail questions and the extras can't carry a question when the bot's own key is at its limit. A review with two skeptics a finding found that bar, the conditional-question routing, the parsing and the missing-key cases, all fixed before merge.
  - **GPT's newer version (2026-12-23).** `EXTRA_FORECASTERS` moves from GPT-6.1 Sol to GPT-6.2 Sol, at the same token prices, one forecast a question. On the one MiniBench round where both versions answered from the same research, the new one scored 7.9 points a question more (59 questions, standard error 3.8). In the Test Bot's [run of that day](https://github.com/robcam55/metaculus-bot/actions/runs/51407309451) it answered 10 of 10, at $0.02 each, against $0.04 for the old one. Gemini stays on Gemini 4 Argon. Gemini 4 Carbon has Argon's token prices but wrote 3.6 times as much in that run: $0.46 a forecast against $0.15. One of its ten answers never came, after two tries of eight minutes. The two were level on that MiniBench round (-0.1, 3.8). Google's own API stopped serving Argon on 12-15, but OpenRouter still has it. Beside three Opus 5.6 forecasts the old pair added nothing measurable on 152 past questions (-0.5, 0.7), so a pair is kept as cover for a day when Claude fails or refuses. This is a second change of members in the week of Opus 5.6, an exception to JUDGING.md's rule of one a week. Going back is the variable alone. Claude's proposal; Rob's go-ahead: "Test, then merge" (chat, 2026-12-23), to a summary that named moving both. Claude held Gemini back because that summary said the prices were the same and the run showed three times the cost.

  — Claude's 2026-10-30 research into the leading bots; Rob's go-ahead that day in chat ("Let's move forward with these changes").
- **Prompt and research rules from the leading bots (2026-10-30).** Rob asked for every avenue that might add a few points, ready to back out if it doesn't help. Two research workflows read Metaculus's analyses and nine open-source bots, then put each candidate past two skeptics, one on the evidence and one on the code. Five changes survived, all small and cheap:
  - **What the bot's own record showed.** Its 61 scored questions (mostly one MiniBench round, made by the older setup) scored +2.3 a question on yes/no (+1.0 on MiniBench's 35), against +9 to +18 on discrete and multiple choice. Status-on-a-date questions averaged about −1. Four of the five worst yes/no misses were Yes outcomes forecast at 13-42%. The binary forecasts averaged 36% against 41% resolved Yes, so no Yes lean showed for the one-sided step to correct.
  - **Yes/no rules.** The criteria restatement, the trajectory question and the soft clock come from nostreambot (10th in Spring 2026, about +12.7 a question in Summer 2026). Its 815-record audit, on its older models, found announced-target questions forecast at 44% for events that happened 8% of the time, about 19 points worse; the other rules each come from a single named miss. The market rule follows the Spring 2026 survey (checking markets r=+0.34, correlational) with nostreambot's caution that thin or stale prices don't anchor. Honest expectation: 0 to +0.5 a question, about $0.02-0.05 more.
  - **Numeric width and price floor.** The evidence on width is thin: the bot's 9 resolved forecaster ranges (3 questions, one model) all held the outcome inside their 10th to 90th percentiles, which a calibrated forecaster would manage about half the time on so few. nostreambot found its non-financial ranges 22% too wide, and its blanket widening moved calibration the wrong way in every segment it measured. So width now follows forecastability, with room for revised reports. The one place ranges ran too narrow was a traded price (XTND, −57.6, the worst question), hence the random-walk floor for prices only. It is defined on the standard deviation of daily moves: a median or average move runs 20-50% smaller for fat-tailed prices and would make the floor that much too narrow.
  - **Research.** Spring 2026's winner read its resolution links; several losses here turned on a source's state (a grid connection, a tide gauge). Web fetch lets the researcher open them. The searched base rate and the venue-by-venue market lines replace a base rate from memory and discourage invented market numbers. About $0.04-0.10 a question more. `web_fetch` and search now run directly; see the 2026-11-04 entry.
  - **Measurement.** Per-question peer scores can't tell +3 from +6 this season (about 700 questions a setup would be needed). The model tags make paired, member-by-member comparisons possible once a second model family is added, and the kinds table shows where points go. bot-review moves to 0.1.2, which reads Metaculus's archived comments in full; with 0.1.1 the members of only 13 of 61 questions survived, likely for that reason.
  - **Judging and backing out.** Judge the rules by the scorecard's by-setup rows, as [JUDGING.md](JUDGING.md) sets out (since 2026-11-08: s4 and later against s1, for the reason given there), not by rank, and only once a few dozen new questions have resolved. Width in particular: until 2026-11-23, under about 75% of outcomes inside the 10th to 90th percentile over 20 or more new numeric questions meant putting a widening line back. Since then that count only flags; a recommendation needs 12 or fewer of 20 questions inside (rule C in JUDGING.md gives the other counts), and it is to score a widened curve on past questions first. `RESEARCH_WEB_FETCH=false` stops the page fetches. `RESEARCH_TOOLS` and `RESEARCH_TOOL_NOTE` change the tools and the note. To drop the prompt rules alone, revert the prompt text in main.py (the binary, multiple-choice, numeric and date prompts, the research brief's added lines, `WIDTH_RULE` and `DAILY_VOLATILITY`) by hand: reverting the whole change would also remove the scorecard tables and the model tags, and move bot-review back to 0.1.1.

  — Claude's 2026-10-30 research into the leading bots; Rob's go-ahead that day in chat ("Let's move forward with these changes ... If they don't seem to meaningfully enhance prediction accuracy, we can back down").
- **Research tools called directly, not from code (2026-11-04).** `web_search_20260209` and `web_fetch_20260209` can run inside code execution, where Claude reads a result only through what its own script prints, and Sonnet 5.5 opened all 4 replies traced in the trial that way. In production that lost most of what was paid for. In 46 of the 71 reports from 10-31 to 11-03, no search reached the writer, though 42 of those were billed all four searches and their Sources lists held the pages. Runs stayed green, because any reply with text counted as worked.
  - **The fault.** The Test Bot's raw trace of 4 replies (2026-11-04) shows it. All 14 billed searches returned pages. Inside code `web_search` returns a JSON string, first scripts treated it as a list and crashed, scripts queued up to 6 searches on a limit of 4, and the first over-limit call ended the script with "Server tool use limit exceeded during code execution." Direct retries were then refused with `max_uses_exceeded`. At most 2 of the 14 searches reached the writer, each as a 1,500-character slice. In the live reports a full blackout wrote about as many cache tokens as a call that ran no search, and 72 Opus reasonings stated "no market" for a lookup that had failed. That a killed script loses what it had printed is *inferred*, because that output is encrypted in the response. That the live runs of 10-31 to 11-03 failed this way is also *inferred*.
  - **Why direct.** Direct search is the only setup with a clean record here, and a result that returns has reached the model by construction. Rewriting the brief alone can't fix a script that loses its output, and more allowance only moves the limit. In the trial, on bot-testing-area questions, all 32 direct searches brought back pages, with no code runs and 0 of 8 reports degraded. A research call cost about $0.20 against $0.12.
  - **Why five searches and two fetches.** Five restores the figure cut on 2026-10-30. With the final answer that is 8 of the server's 10 rounds, and a paused reply is thrown away whole because litellm can't continue it. Six would cost about $0.04 more and leave one round spare. The trial never reached that limit: a direct reply took at most 5 rounds of tool calls.
  - **A note only on this route.** The shared brief goes to `:online` and Perplexity too, so the allowance and the order sit in a system note built from the tools' own numbers. Two searches cover the four venues, and "lookup failed" gives a failure its own word, so it can't read as "no market".
  - **A watch across runs (`research_watch.py`).** A report counts as degraded if it stopped early, its searches failed, its billed searches left under 15,000 fresh tokens, or its own tally says most lookups failed, which counts only when some search truly failed. On the first live report, on 2026-11-04, all 5 searches brought back pages, yet Claude counted those that found nothing relevant as failed. A call that raised counts too, unless Anthropic refused it at the spend limit: that isn't lost research, and its own alert says so. 6 of the last 12 opens one issue a week. Most runs carry one question, so a per-run rule rarely sees enough: simulated on real run sizes, it took a median 35 hours to notice against 10. In filtered mode the token rule caught 1 of 3 failed reports in the trial, so a rollback to `filtered:4` is watched less well.
  - **Backing out.** `RESEARCH_TOOLS=filtered:4` sends the old request (since s7 with metaculus.com blocked); `basic:5` tries the older tool versions; `direct:4` cuts cost and rounds.

  — Rob's go-ahead of 2026-11-04 ("Yes, fix it"), built in [#17](https://github.com/robcam55/metaculus-bot/pull/17), with the Test Bot's results there. The mechanism is from the trial's trace; its match to the live fault is *inferred*. Five searches, the note, the 15,000-token rule, the 6-of-12 alert (with spend-limit refusals left out of it), keeping its window in the Actions cache and logging code output on the Test Bot were Claude's proposals, which Rob ratified on 2026-11-04 ("All recommended"). The tally's limit came from the first live report and was also Claude's, built in [#18](https://github.com/robcam55/metaculus-bot/pull/18); Rob approved it that day ("Go ahead and merge the corrections").
- **Empty web research waits once for the next run (2026-11-08).** In the first 12 live reports after the direct tools, 2 (46340 on 11-05, 46344 on 11-06) ended with a call to a tool the bot doesn't run, stopped at `tool_calls` and came back empty, so those questions were forecast on AskNews alone. AskNews gives no reading of the resolution source and no volatility for a price. Now such a question waits for the next run, 20 minutes later, unless it closes within 45 minutes, the same margin as the no-blind-forecast rule.
  - **Why a wait, not other tools.** Switching every question to the older tool versions (`RESEARCH_TOOLS=basic:5`) would change research on the questions that work too, on versions this bot had never run. A wait touches only the questions that failed.
  - **Once per question.** The questions that waited are kept by URL in the research watch's file in the Actions cache, so a fault that emptied every reply would cost each question one extra research round (about $0.21, up to about $0.40 with two long pages, and one AskNews call), not one every run until it closed. Only the scheduled tournament runs keep that file, so a Test Bot or Cup run never waits: it has no later run to wait for.
  - **Failed counts as empty.** Web research that raised an error waits too; a refusal at the spend limit doesn't, since the forecasts on that key would fail as well.
  - **The run stays green.** A wait is expected now and then, and a red run emails Rob. The research watch still counts each empty report toward its 6-of-12 alert, and the run page names the questions that wait.
  - **The tool's name is logged.** Each research line on the run log now names any tool called besides web search and fetch, and a reply that stops at `tool_calls` counts as stopped early, even with text before the call.

  — Rob's go-ahead of 2026-11-08 ("All recommended") to the wait-and-retry on the [next-steps page](https://claude.ai/artifact/7Lazv9L3zN6bP3sif7z3xi), which replaced Claude's earlier `basic:5` recommendation. That page described the wait, the 45-minute margin and logging the tool's name. Waiting only once, remembered between runs, counting a failed reply as empty and leaving the run green were Claude's design choices, which Rob ratified in chat on 2026-11-08 ("Merged, all ratified"). Three more were Claude's, put to him separately, and he ratified them the same evening ("Ratified, all five"): keeping that memory as the questions' page URLs in the research watch's cached file, which widens the 2026-11-04 cache exception; not waiting after a refusal at the spend limit; and counting a reply that stops at `tool_calls` as stopped early in the research watch.
- **Setups dated in one list, and judging rules written before the data (2026-11-08).** Until now the scorecard could split forecasts only by whether their comment had the "Model:" line, so the extra members (11-01), the research fix (11-04) and the empty-report wait (11-09) would have shared one "since 2026-10-30" row. A skeptic's review of the enhancement queue found that every later decision depends on telling these apart.
  - **How a forecast gets its setup.** `setups.py` lists each change that alters forecasts, with the time it went live: the merge for code, the variable's update time for a setting. For s1–s5 the scorecard uses posting time and the presence of the model line. From s6 it reads an explicit setup line in the summary. Missing or late comments leave attribution unknown unless the submission predates s2. The confirmed submission tables work independently of comments.
  - **Judging rules first ([JUDGING.md](JUDGING.md)).** Written on 2026-11-08, before the 11-09 review, the first to include forecasts made after 10-31. Peer scores have a standard deviation of 25 to 35 a question, so the rules set minimum samples and a 2-standard-error bar. They prefer paired and process measures, and they judge the prompt rules on s4 and later, because s2 and s3 lost most of their research.

  — Rob's go-ahead of 2026-11-08 ("All recommended") to the setup tag and to writing the judging rules before Monday's numbers, on the [next-steps page](https://claude.ai/artifact/7Lazv9L3zN6bP3sif7z3xi). The judging rules with their thresholds, judging rule A on s4 and later, and tagging by run time rather than in the comment were Claude's choices, which Rob ratified in chat on 2026-11-08 ("Merged, all ratified"), at about 8:56 PM ET, just after merging #21 and before any review run with the by-setup rows.
- **Judging rules A, C and D amended, and the review reads the season (2026-11-23).** A [design review](https://claude.ai/artifact/S74Ts4ARAnva1rCqqYopcZ) of 2026-11-12 compared the bot with a design made by designers who never saw it, and had skeptics recompute every figure. It found that three of the judging rules could not give the verdicts they promised.
  - **Rule A's baseline.** The rule named s1 as 129 questions at +7.9, the page printed 143 at +10.1, and neither was the season: the weekly review read only the last 30 days, so six early questions (five scored, summing to −81) had already left it. Joining the saved reviews question by question gives +9.0 ± 2.0 over 159 scored s1 questions. The baseline is now frozen by tournament (FutureEval +16.0 ± 4.8 over 41, MiniBench +6.6 ± 2.1 over 118) and weighted to the mix of the questions it is compared with. A non-firing verdict reads "no large harm seen": at 40 questions the comparison cannot see less than about 9 points.
  - **Rule C's line.** Under 75% of 20 fires about one time in five for a forecaster whose true rate is 80%, and its remedy put back a prompt line the first setup already had. It now counts one outcome per question from s4 on, flags at 75%, recommends only at 12 or fewer of 20, and the recommendation is an offline test first. Outcomes beyond a bound are left out of the count and listed: the review holds no bounds, and one question that scored +99.7 had counted as three misses.
  - **Rule D's missing row.** The rule compares the aggregate with Opus alone, and no row showed it. The scorecard now prints the posted aggregate against what the Opus forecasts alone would have posted, which is also the Claude-only reading of yes/no and multiple-choice questions since other models joined. Member rows come again for s4 on, because the s3 pairs were made while research was failing.
  - **The review window.** `bot-review` now reads 120 days back, by default and on the schedule, so the weekly page covers the season and by-setup rows keep their questions. A hand run from the pull request's branch proved the tool takes 120 days before this was merged. The run's `days` input now reaches the script through the environment.
  - **After data.** The amendments were proposed on 2026-11-12 from the 11-09 review, before any later-setup row had been read, but ratified on 11-23, after the reviews of 11-16 and 11-23 had printed rows for s3 and four questions from s4 on. JUDGING.md records them as changes made after data. On the 11-23 rows the old and new wording give the same verdicts.

  — Rob's choice of 2026-11-23 in chat ("All recommended"), option A of decision 2 on the [design review](https://claude.ai/artifact/S74Ts4ARAnva1rCqqYopcZ). That page put to him the frozen by-tournament baseline, the "no large harm seen" wording, rule C's row, counting unit, start at s4, 12-of-20 line and offline-test remedy, leaving beyond-bound outcomes out, rule D's row, splitting member rows by setup, and the 120-day window. The baseline figures changed between the page (FutureEval +19.2 over 30) and the merge (+16.0 over 41) because 11 more s1 questions resolved; using every s1 question on file was Claude's choice, as were the mean-percentile definition of a question's range and the 19, 27 and 34 counts; not otherwise ratified.
- **Three fixes, and an alert for each outside model (s7, 2026-12-17).** An audit in December 2026 looked for points the bot leaves on the table. These are its small, cheap findings; the larger one, a forecaster that does its own research, is a separate change.
  - **Number curves with a much smaller step.** The package joins the six stated percentiles with straight lines and runs on to the question's bounds, so at the 10th and 90th percentiles the probability drops about eightfold (the median of 1,213 edges at open bounds), at a point where no forecaster put a step. On 169 of the 187 scored number questions (those with saved answers) the outcome landed just past those edges 21 times, where the curve expected 12.3; most of the excess is on the 75 asked since November 4. The tail is now the average of that straight line and one that starts at the density the forecaster stated and fades, which leaves a drop of about 1.8 times. Replayed on the same 169 questions it scores +2.7 ± 0.9 a question, but a few large misses make most of that. The honest expectation is about +1.5 a number question (0.5 to 3), and about -1.4 if the old curve was exactly right. The package also moved a value stated at a closed bound 1% of the range inside it (one unit when the range is over 100), which took most of the probability out of the first bucket when the likeliest answer was 0; that value now stays at the bound. `_cdf_at` in `forecast_guards.py` replaces the package's method at start-up, as the bounded standardization does. Its straight lines between the levels also repair a fault that wasn't known before: on ranges of about 1,000 to 8,000 the package refused an answer that repeats a round value on the edge of a bin (1,000 four times on 0 to 2,000), so when every forecaster answered that way the question wasn't posted.
    - **Two rules that read these curves.** A review before the merge found two that the new tails upset. The mixture leaves out a forecast far from the others by the ranges of these curves, and the new tails made the ranges narrower, so the rule would have dropped ordinary disagreement. It now asks for a gap of more than half the middle range's width, which keeps it about as strict as it was. Where most forecasts lie past an open bound the curves stop at the bound and that range has almost no width, so the rule then takes the width the forecasts stated. The package also asks every step of a curve for 0.00005, however many bins the question has, and on a question with more than 200 bins the new tails can fall below that. Metaculus asks for 0.01 divided by the number of bins, and now the check does too. On 12,000 made-up questions the new code refused nothing that the old code posted, and no curve broke Metaculus's rules; none of the 202 real number questions on file leaves a forecast out, before or after.
  - **Live pages, up to 25,000 tokens.** Web fetch may hand back a stored copy unless told not to. 17 of 161 research reports said the page they opened was an old one, some by more than two months. Those questions averaged +2.7 ± 2.9 against +9.3 ± 1.6 for the rest, which suggests a cost and doesn't prove one. `web_fetch_20260309` is the first version that takes `use_cache: false`. The cap rose from 8,000 tokens because a long file lost its newest rows: NOAA's monthly El Niño table was cut off at 2011. The cap holds about 100 kB of prose but only about 40 kB of numbers, so a long daily table can still lose its newest rows, and it doesn't apply to PDFs. Two full pages add about $0.10 to $0.13 a question. There are still two fetches, for the server's 10 rounds. `filtered:4` still sends the request as it ran before 2026-11-04, the old version and cap included, with only metaculus.com blocked; `basic` takes the new cap but has no such setting. Nothing falls back to the old version if Anthropic refuses the new one, so it was tried first. In two Test Bot runs on 2026-12-17 ([one](https://github.com/robcam55/metaculus-bot/actions/runs/50079032359), [two](https://github.com/robcam55/metaculus-bot/actions/runs/50081021401), the second with metaculus.com blocked) all 7 page opens worked, and 5 were dated to that minute. The other two were of one Wikipedia page, which came back both times as the same copy from December 13, so the setting doesn't reach every site. `RESEARCH_WEB_FETCH=false` stops page opens at once. Bringing stored copies or the package's tails back takes a code change; the settings of 2026-11-04 don't do it.
    - **Never a page on metaculus.com.** Opened live, each page is an automated visit, and Metaculus's terms (last changed 2026-12-03) allow those only through its API. The block costs little: 6 of 237 saved research reports gave a community forecast from Metaculus, each out of date or for another question, and none of the 73 under s6 did. Search results can still name its questions. The research note says the site can't be fetched, so no page open is wasted on it.
  - **An answer stated twice.** Since s6 a yes/no reply with two answer lines failed even when both gave the same number: 5 of the 144 replies from 12-13 to 12-16. One question failed for it on 12-15 and waited for a later run. A reply that ends with its answer, and whose other answer lines all give the same number, now passes.
  - **One issue for each silent model.** On 12-15 both outside models failed on one question, for want of credit on Rob's OpenRouter key, and the existing alert opened [issue 34](https://github.com/robcam55/metaculus-bot/issues/34). From that question to 12-17 Gemini 4 Argon was missing on 24 of 29 and GPT-6.1 Sol on 6, and nothing more was told: one of the two usually still answered, and the open issue covered the two later questions that lost both. Now a model that gives no forecast on any question of a run, while another still answers on one of them, opens an issue titled by model and month, which counts only while open. A model that fails on one question and works on another in the same run is only annotated, as before. So is a run's one answer that came back but couldn't be read: that caused all four single failures on the 164 questions forecast from 11-04 to 12-05 that had resolved by 12-14, and the model wasn't silent. A reply that was cut off or blank is not such an answer (`NoReply`), and opens the issue. Most runs carry one question, so one passing outage can open an issue; its text says how to tell.

  — Rob's go-ahead of 2026-12-17 in chat ("Build it"), to changes 3, 4 and 5 and the alert on the [December audit](https://claude.ai/artifact/7u8Ls1kiZH2fzkJPRWzjP2), built in [#35](https://github.com/robcam55/metaculus-bot/pull/35). Claude's choices, not otherwise ratified: the tail's formula, the mixture's wider gap, the step check above 200 bins, the 25,000-token cap and its use in `basic`, blocking metaculus.com, what counts as the same number, and the alert's rule (one run, one model, the exception for one unreadable answer), title and text.
- **A second forecaster that does its own research, off by default (2026-12-17).** One Claude Opus conversation a question (5.5 when it was built and tried, 5.6 since s8) with web search, live pages and a code sandbox (`agent_forecaster.py`). What it does and its limits are under [Second forecaster](#second-forecaster).
  - **Why another kind of forecaster, not another copy.** The panel's members all read the same two research reports, so they miss the same facts. The [December audit](https://claude.ai/artifact/7u8Ls1kiZH2fzkJPRWzjP2) read 45 questions and found that the panel reasons well from what it is given and loses points where the research stopped a step early. In recent MiniBench rounds Metaculus's own bots did better as agents with tools than as plain forecasters, for all 18 models with at least 40 shared questions, by about 7 points a question. BotSoup already does part of that work, so the audit expects about 3.
  - **Why averaged half and half, not a sixth member or a replacement.** The yes/no average drops the highest and lowest of the panel's answers, and the audit's test agents were one of those on 22 of 31 questions. An even average never scores below the mean of its two parts, so it gains even if the agent is only as good as the panel.
  - **Why it can't count by a setting alone.** A repository variable changes without a review or a record, and the scorecard groups forecasts by the setups in `setups.py`. So `AGENT_MODE=blend` also needs an entry there, which is a pull request.
  - **Why Anthropic's own library, beside `forecasting-tools`.** A question takes several requests in one conversation, with the model's thinking passed back unchanged, pauses to resume and a running cost. The package's wrapper hides those parts. `anthropic` is pinned to one exact version.
  - **Why it is tried on closed questions, never on open ones.** The audit's plan was a silent run beside the panel on about 20 live questions. Metaculus asks bot makers not to test on a tournament's open or upcoming questions, and forbids changing a bot after previewing its forecasts on them (the two pages linked under [Second forecaster](#second-forecaster); a web search quoted them, the pages themselves weren't opened). So the silent mode was taken out before it ever ran on a live question. A question that has closed and not resolved is nearly the same task (there can be later news to read), and nothing can be posted on it.
  - **What 20 questions can show.** The audit's test agents ran in Claude Code with other tools. 20 questions show how often this one fails, how long it takes and what it costs: [none of 20, 71 seconds and $0.70 a question](https://github.com/robcam55/metaculus-bot/actions/runs/50134525044). They can't show whether it forecasts better. A sealed test gives a first look: 72 tournament questions that the bot forecast from 12-13 to 12-16, answered by the audit's agents after they had closed and before any resolved. It can show that the average is clearly worse, but it is too small to prove a gain of 3 points. Its first, partial reading is due on 12-27 and the final one after 2027-01-08 ([JUDGING.md](JUDGING.md), rule J). The bot isn't tuned on it. Those agents could load web data straight into their code, and did on 61 of the 72. This one's code has no internet access unless `:both` is on, so it may do less well than that test shows.
  - **Why a failing question gets two tries at most.** A question that isn't posted is taken up again every 20 minutes, and this forecaster would be paid again each time, for as long as whatever makes it fail lasts. The private log remembers, so the count outlives a run.

  — Rob's go-ahead of 2026-12-17 in chat ("Build it"), to the [December audit](https://claude.ai/artifact/7u8Ls1kiZH2fzkJPRWzjP2)'s plan: build it switched off, run it silently on about 20 questions, score the sealed test, and ask him again before its forecasts count. Built in [#36](https://github.com/robcam55/metaculus-bot/pull/36). Claude's choices, not otherwise ratified: closed questions for those 20 in place of live ones, the model and its effort, the prompt, the tools and every limit, what it is told, posting the panel's forecast alone after a failure or a refusal, the 25-minute and 10-minute cutoffs, the two tries, the test for going further, and the second switch (`agent=True`) in `setups.py`.

- **Claude Opus 5.6 forecasts in place of Opus 5.5 (s8).** The panel's three Opus forecasts run on `claude-opus-5-6`, and so does the second forecaster, which is still off and has only been tried on Opus 5.5. The price is the same ($4 and $20 a million tokens) and effort stays `high`. One other change goes live with it: every prompt now says when the question opened, because some questions ask about what happens after that ([#40](https://github.com/robcam55/metaculus-bot/pull/40)).
  - **Evidence.** On 2026-12-23 both models answered 152 of the bot's own resolved questions again (asked 2026-11-04 to 12-05), twice each, from the research report saved when each was asked, with no web access and each question's own date. Two Opus 5.6 forecasts scored 4.5 points a question above two of Opus 5.5 (standard error 1.4), and 2.5 above (0.7) once averaged with the live GPT and Gemini forecasts. The replayed Opus 5.5 scored the same as the live one (-0.2, 1.0), so the test itself adds nothing.
  - **What that test was not.** The answers came from Claude Code sessions of about nine questions each, not from the bot's own calls. The panel in it had two Opus forecasts, not three. Nine of the 161 questions are left out, because the model's safeguards stopped one session.
  - **What to expect.** Claude expects about 1.5 points a question live, with GPT and Gemini answering (0 to 3). That is a judgment, below what was measured, because it is one stretch of questions, and because of the next point. It overlaps with what the second forecaster should add, so the two don't add up.
  - **Why a backtest counted here.** The rule in the model-watch entry below is not to judge a new model on past questions, because it may know the outcomes: Opus 5.6's training data runs to October 2026. These questions all opened after that, and it was checked. Asked about 30 dated news facts from November 3 to December 9, twice, it got 4 of 60 right and Opus 5.5 got 5, which is guessing; about facts from July it got 19 of 30 and Opus 5.5 none. So there is no sign that it remembers these outcomes, though the facts were general news, not the questions themselves. It does know more recent background. Without any research it did better on multiple choice (+20, 6) and on the earliest questions (+12, 8), and that part of the gain may fade as the knowledge ages.
  - **Still to come.** Opus 5.6 also answered 91 questions before any of them resolved. They are scored on 2026-12-27 and 2027-01-10 (JUDGING.md rule K).
  - **Tried in the same test and not used.** Maximum effort (+0.6, 1.2), a last Opus 5.6 call that reads all five answers and gives the forecast (+0.3, 0.5), and eleven percentiles in place of six (+0.6, 1.6).
  - **If it refuses.** Opus 5.6's safeguards stop some biology and AI-research prompts that Opus 5.5 answers. If they stopped two of the three forecasts, the question would be lost, GPT's and Gemini's answers with it. So a forecast it refuses is asked of Opus 5.5 with the same settings (`REFUSED_THEN` in `budget.py`). That forecast says so in its first line, and the run page shows a warning. Its "Model:" line still names Opus 5.6, the one that was asked, so the scorecard counts it there. A finished answer that follows a blank reply now counts too; it used to be thrown away.
  - **Access.** It needs an API account that allows 30-day data retention. Without that every call fails, while the key check, which uses Haiku, stays green. The Test Bot's [run of 2026-12-23](https://github.com/robcam55/metaculus-bot/actions/runs/51407309451), on ten closed questions with nothing posted, shows that it answers. It ran on the branch that also moves the research to Sonnet 5.6. All 30 of its forecasts came back, none refused or cut off, at $0.058 each, against $0.066 for Opus 5.5 before.
  - **Going back.** `BUDGET_TIER=sonnet-3` takes the bot off Opus at once, without a merge. To return to Opus 5.5, put its two ids back in `budget.py` and in the tests that name them, with a setup of its own.

  — Claude's proposal of 2026-12-23, in the review Rob asked for that day in chat ("Now that Opus 5.6 is out, I want to make sure that we are using the most cutting-edge methods to beat the field and make our predictions as accurate as possible"). Rob's go-ahead: "Test, then merge" (chat, 2026-12-23), to a summary that named the test, this change, the opening date, setting aside one change per area a week, and the rules for judging the new models. Claude's reading: that ratifies JUDGING.md rule K. Claude's choices, not otherwise ratified: asking Opus 5.5 after a refusal, moving the second forecaster along, one members table for each version of Opus, the 1.5 points (0 to 3), and rule J as changed that day.
- **Claude Sonnet 5.6 does the research in place of Sonnet 5.5 (s9).** The panel's web research call runs on `claude-sonnet-5-6`, with the same price ($2 and $10 a million tokens), tools and limits. The cheaper budget tiers and the Cup, which forecast on the same id, move with it.
  - **Evidence.** On 2026-12-23 both models researched the same 24 closed questions, on the bot's brief and its limits of five searches and two pages, in Claude Code. Two graders, who weren't told which report was whose, marked each question's deciding facts. 61% of them were in Sonnet 5.6's reports with a current value, and 53% in Sonnet 5.5's (8 points apart, standard error 6). The rule written beforehand asked only that the new model not be clearly worse. So this shows no loss and doesn't prove a gain. Claude expects about +0.5 points a question (-0.5 to +2).
  - **Effort is now set.** Sonnet 5.5 thinks at `high` when nothing is sent, Sonnet 5.6 at `medium`. So the call sends `high` (`RESEARCH_EFFORT`), with the forecasts' room of 32,000 tokens and 8 minutes. On Metaculus's credits no effort is sent, and it would run at `medium`.
  - **One sentence more in the brief.** It now says that its only tools are `web_search` and `web_fetch`. Of 269 live research calls, 7 ended without a report, and 5 of those had asked for a tool that doesn't exist. The test above ran without that sentence.
  - **Cost.** About 19 cents more a question. In the Test Bot's [run of 2026-12-23](https://github.com/robcam55/metaculus-bot/actions/runs/51407309451) the call cost $0.40 on average, against $0.21 for Sonnet 5.5 live on the same ten questions (standard error of the difference 2 cents). It used all five searches every time, where Sonnet 5.5 used two to five, and wrote three times as much. The test in Claude Code had put the gap at 4 cents. In a month of 170 to 240 questions it is about $32 to $46 more.
  - **Not used: Opus 5.6 for this call.** In the Claude Code test its reports held 68%, which is 7 points (5) above Sonnet 5.6 for about 18 cents more there. The rule asked for 10.
  - **What it leaves open.** Agents with the second forecaster's instructions had 90% of the same facts. The judges who listed the facts had read those answers, which flatters them, but on the first fact each judge named it was still 98% against 69% for Sonnet 5.5. One call with two pages misses what sits in a data service: weather models, daily tables, betting lines.
  - **Going back.** Put Sonnet 5.5's two ids back in `budget.py` and in the tests that name them, with a setup of its own.

  — Claude's proposal of 2026-12-23, in the same review as the Opus 5.6 entry. Rob said "Test, then merge" that day, to a summary that put the extra cost at about 4 cents. The run then showed 19, so Claude held this change and asked again. **His answer at that cost: not given yet. Add his words and the date here before merging.** Claude's choices, not otherwise ratified: the test and its rule, keeping the effort at `high`, the longer time limit, the added sentence, moving the cheaper tiers and the Cup along, the +0.5 points, and JUDGING.md rule L.
- **New Claude models flagged daily, never switched to automatically (`model_watch.py`).** Rob asked on 2026-10-28 to evaluate each new Claude release so the bot doesn't fall behind, by auto-update or at least a notice. A notice was chosen over an automatic switch for four reasons. Anthropic's model ids are fixed versions with no "latest" alias. Haiku 5.5 and Sonnet 5.5 each rejected a setting the bot sent, which would have failed every question until fixed. A new tier can cost far more (Fable 5.1 is 2.5 times Opus 5.5). And litellm must know a new model's price before the spend figures work. The check lists models through Anthropic's Models API, which costs nothing, and opens one issue per model released after 2026-10-28. The Test Bot's trial inputs let a new model be tried on bot-testing-area questions, which the rules allow, before a switch. Quality isn't judged by backtests, because a newer model may have seen the outcomes in training. Since 2026-12-23 there is one exception, for questions that opened after its training ended, with a check of what it knows (the Opus 5.6 entry above; Claude's proposal). In [#13](https://github.com/robcam55/metaculus-bot/pull/13).

  — Claude's 2026-10-28 health review; Rob's go-ahead that day, built in [#13](https://github.com/robcam55/metaculus-bot/pull/13).

---

# Simple Metaculus forecasting bot (template README)
This repository contains a simple bot meant to get you started with creating your own bot for the AI Forecasting Tournament. Go to https://www.metaculus.com/futureeval/participate/ for more info and tournament rules (and then go to the  "Getting Started" section of our [resources](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#want-to-join-the-ai-forecasting-benchmark) page).

**Brand new to this?** You can get a working bot running in about 5 minutes without writing a single line of code — just fork this repo, paste two API keys into GitHub, and click "Run workflow". See **[Quick start](#quick-start--fork-and-use-github-actions)** below.

In this project are 2 files:
- **main.py**: Our recommended template option that uses the [forecasting-tools](https://github.com/Metaculus/forecasting-tools) package to handle a lot of stuff in the background for you (such as API calls). We will update the package, thus allowing you to gain new features with minimal changes to your code.
- **main_with_no_framework.py**: A copy of main.py but implemented with minimal dependencies. Useful if you want a more custom approach.


Join the conversation about bot creation, get support, and follow updates on the [Metaculus Discord](https://discord.com/invite/NJgCC2nDfh) 'build a forecasting bot' channel.

## 30min Video Tutorial
This tutorial shows you how to set up our template bot so you can start forecasting in the tournament.

[![Watch the tutorial](https://cdn.loom.com/sessions/thumbnails/fc3c1a643b984a15b510647d8f760685-42b452e1ab7d2afa-full-play.gif)](https://www.loom.com/share/fc3c1a643b984a15b510647d8f760685?sid=29b502e0-cf64-421e-82c0-3a78451159ed)

If you run into trouble, reach out to `ben [at] metaculus [.com]`


## Quick start -> Fork and use Github Actions
The easiest way to use this repo is to fork it, paste in two API keys, and click "Run workflow". After that, the bot will keep forecasting on new questions automatically every 20 minutes — no local setup needed.

1) **Fork the repository** — go to the [repository](https://github.com/Metaculus/metac-bot-template) and click **Fork** in the top right.
2) **Add your two API keys as repository secrets** — in your fork, go to `Settings → Secrets and variables → Actions → New repository secret`. Add these two (names must match exactly, all caps):
   - **`METACULUS_TOKEN`** — create one at https://www.metaculus.com/futureeval/participate/ (see the [resources page](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#creating-your-bot-account-and-metaculus-token) if you get stuck).
   - **`OPENROUTER_API_KEY`** — get free credits via [this form](https://forms.gle/aQdYMq9Pisrf1v7d8), or make your own key on [OpenRouter](https://openrouter.ai/). You can also use `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `PERPLEXITY_API_KEY`, `ASKNEWS_SECRET`, etc. — these all work out of the box if you set them. (In this bot, `main.py` forecasts only with `OPENROUTER_API_KEY` or `ANTHROPIC_API_KEY`; with neither it stops at start-up.)
3) **Enable Actions** — click the `Actions` tab, then click `I understand my workflows, go ahead and enable them`.
4) **Run the test workflow to confirm everything works** — go to `Actions → Test Bot → Run workflow → Run workflow` (green button). This forecasts on whatever's currently open in the [bot-testing-area tournament](https://www.metaculus.com/tournament/bot-testing-area/) so you can verify your setup posts forecasts to Metaculus end-to-end. Once the run finishes (~3–5 min), check your bot's profile on Metaculus to confirm the forecasts landed.
5) **You're done!** The `Forecast on new AI tournament questions` workflow is already enabled and will run every 20 minutes, picking up any new tournament questions and skipping ones it has already forecast on.

To pause your bot, go to `Actions → Forecast on new AI tournament questions → ... (top right) → Disable workflow`.

### Testing your changes against the GitHub Actions workflow
You can run any workflow against any branch — no need to merge to `main` first, and no need to fork if you have push access to this repo.

1. Push your branch to GitHub: `git push origin <your-branch>`.
2. In the repo's Actions tab, pick the workflow you want to run (e.g. `Test Bot`) and click **Run workflow** (top right).
3. Use the **"Use workflow from"** dropdown to select your branch instead of `main`, then click the green **Run workflow** button.

The runner checks out your branch and uses the repo's existing secrets — those are scoped to the repo, not the branch, so they work for any branch in the same repo. This works for all three workflows.

## API Keys
Instructions for getting your METACULUS_TOKEN, OPENROUTER_API_KEY, or optional search provider API keys (AskNews, Exa, Perplexity, etc) are listed on the "Getting Started" section of the [resources](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#want-to-join-the-ai-forecasting-benchmark) page.

## Changing the Github automation
To run a different script under the same workflows, edit the `poetry run python main.py` line in the appropriate file under `.github/workflows/` and replace `main.py` with your script. The workflows that exist:
- `test_bot.yaml` — manual-trigger smoke test against the bot-testing-area tournament.
- `model_watch.yaml` — daily check for new Claude models (opens an issue; switches nothing).
- `run_bot_on_tournament.yaml` — every 20 min on the live AIB tournament + MiniBench.
- `run_bot_on_metaculus_cup.yaml` — every 2 days on the Metaculus Cup.

**To run `main_with_no_framework.py` via GitHub Actions instead of `main.py`:** open the workflow file you want and change `poetry run python main.py` to `poetry run python main_with_no_framework.py`. That's the only change required.

## Editing in GitHub UI
Remember that you can edit a bot non locally by clicking on a file in Github, and then clicking the 'Edit this file' button. Whether you develop locally or not, when making edits, attempt to do things that you think others have not tried, as this will help further innovation in the field more than doing something that has already been done. Feel free to ask about what has or has not been tried in the Discord, see [other bot's self-descriptions](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#what-are-other-bots-doing), or read bot's [open source code](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#open-source-bots).

## Run/Edit the bot locally
Local development is optional — most new users can run the bot entirely from GitHub Actions (see [Quick start](#quick-start--fork-and-use-github-actions)). Set up locally only if you want faster iteration on your prompts/code.

### 1. Clone the repository
```bash
git clone https://github.com/Metaculus/metac-bot-template.git
cd metac-bot-template
```
If you've already forked the repo, replace the URL with your fork's URL (copy it from your fork's page in the browser).

### 2. Install Python 3.11+ and Poetry
You need:
- **Python 3.11 or newer** — get it from [python.org](https://www.python.org/downloads/) (or your OS package manager / `pyenv` / whatever you prefer).
- **Poetry** — see Poetry's [install docs](https://python-poetry.org/docs/#installation). The `pipx install poetry` route works on macOS, Linux, and Windows.

Confirm both are on your `PATH`:
```bash
python --version    # 3.11.x or higher
poetry --version
```

(Optional, recommended) Keep the virtualenv inside the project directory so your editor picks it up automatically:
```bash
poetry config virtualenvs.in-project true
```

### 3. Install dependencies
From inside the cloned repository:
```bash
poetry install
```

### 4. Set your API keys
Copy the template and fill in your real keys:
```bash
cp .env.template .env
```
Then open `.env` in any text editor and replace each `REPLACE_ME` with your real key. At minimum you need `METACULUS_TOKEN` and one LLM key: `OPENROUTER_API_KEY` (recommended) or `ANTHROPIC_API_KEY`. With both missing or empty, `main.py` stops at start-up; a line left as `REPLACE_ME` counts as set, so that stop doesn't fire for it. See the comments inside `.env.template` for where to get each one.

### 5. Run the bot
**First run — smoke-test against the [bot-testing-area tournament](https://www.metaculus.com/tournament/bot-testing-area/):**
```bash
poetry run python main.py --mode test_questions
```
You'll see a one-line startup banner, forecasting progress logs, then a `🎉 Bot submitted N forecast(s)` banner with direct links to each forecast on Metaculus.

**Forecast on live AIB tournament + MiniBench:**
```bash
poetry run python main.py --mode tournament
```

**Forecast on the Metaculus Cup:**
```bash
poetry run python main.py --mode metaculus_cup
```

**Run the no-framework reference implementation instead:**
```bash
poetry run python main_with_no_framework.py
```
This file has no `--mode` flag; it's controlled by the constants at the top of the file (`SUBMIT_PREDICTION`, `USE_EXAMPLE_QUESTIONS`, `TOURNAMENT_ID`, etc.). Flip `USE_EXAMPLE_QUESTIONS = True` to point it at the bot-testing-area tournament instead of the live AIB.

To stop publishing forecasts (dry-run mode):
- `main.py`: set `publish_reports_to_metaculus=False` in the `SummerTemplateBot2026(...)` constructor near the bottom.
- `main_with_no_framework.py`: set `SUBMIT_PREDICTION = False` at the top.

## Reviewing how your bot did

Once your questions start resolving, the community-member-maintained optional
[bot-review](https://github.com/LouisP96/metaculus-bot-review) integration scores them and
helps to diagnose any reasoning errors.

```bash
poetry install --with integrations
poetry run bot-review review --resolved-since 120
```

A weekly workflow and a Claude Code skill come with it. See the
[integrations README](integrations/README.md#bot-review).

## Example usage of /news and /deepnews:
If you are using AskNews, here is some useful example code.
```python
from asknews_sdk import AsyncAskNewsSDK
import asyncio

"""
More information available here:
https://docs.asknews.app/en/news
https://docs.asknews.app/en/deepnews

Installation:
pip install asknews
"""

client_id = ""
client_secret = ""

ask = AsyncAskNewsSDK(
    client_id=client_id,
    client_secret=client_secret,
    scopes=["chat", "news", "stories", "analytics"],
)

# /news endpoint example
async def search_news(query):

  hot_response = await ask.news.search_news(
      query=query, # your natural language query
      n_articles=5, # control the number of articles to include in the context
      return_type="both",
      strategy="latest news" # enforces looking at the latest news only
  )

  print(hot_response.as_string)

  # get context from the "historical" database that contains a news archive going back to 2023
  historical_response = await ask.news.search_news(
      query=query,
      n_articles=10,
      return_type="both",
      strategy="news knowledge" # looks for relevant news within the past 60 days
  )

  print(historical_response.as_string)

# /deepnews endpoint example:
async def deep_research(
    query, sources, model, search_depth=2, max_depth=2
):

    response = await ask.chat.get_deep_news(
        messages=[{"role": "user", "content": query}],
        search_depth=search_depth,
        max_depth=max_depth,
        sources=sources,
        stream=False,
        return_sources=False,
        model=model,
        inline_citations="numbered"
    )

    print(response)


if __name__ == "__main__":
    query = "What is the TAM of the global market for electric vehicles in 2025? With your final report, please report the TAM in USD using the tags <TAM> ... </TAM>"

    sources = ["asknews"]
    model = "deepseek-basic"
    search_depth = 2
    max_depth = 2
    asyncio.run(
        deep_research(
            query, sources, model, search_depth, max_depth
        )
    )

    asyncio.run(search_news(query))
```

Some tips for DeepNews:

You will get tags in your response, including:

<think> </think>
<asknews_search> </asknews_search>
<final_response> </final_response>

These tags are likely useful for extracting the pieces that you need for your pipeline. For example, if you don't want to include all the thinking/searching, you could just extract <final_response> </final_response>


## Integrations

The **[integrations/](integrations/)** folder contains example scripts that integrate third-party tools with the bot template. 

See the [integrations README](integrations/README.md) for available integrations and how to add your own.

## Ideas for bot improvements
You can find some ideas of what you can do to improve this template by taking a look at what other bots have done [here](https://www.metaculus.com/notebooks/43497/what-are-other-bots-doing/). You can also look at research done by Metaculus and the field in the [research section](https://www.metaculus.com/notebooks/38928/ai-benchmark-resources/#research-reports-and-overview-of-the-field) of the bot resources page. Asking an LLM to read through everything and give ideas may be a decent place to start. Please try to do something new, or something that is a spinoff (or better implementation) of what others have done. We don't want to test the same idea multiple times.
