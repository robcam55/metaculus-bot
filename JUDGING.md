# Judging the bot's changes

Written on 2026-11-08, before the weekly review of Monday 2026-11-09 (06:00 UTC) and before
anyone read a scorecard row for a forecast made after 2026-10-31. These rules say in advance
which numbers mean keep, revert or wait, so a lucky or unlucky first week can't drive a
change. They were Claude's proposal. Rob approved writing them on 2026-11-08 ("All recommended")
and ratified them in chat at about 01:56 UTC on 2026-11-09 (8:56 PM ET on 11-08; "Merged, all
ratified"), the thresholds and rule A's start at s4 included, before any review run with the
by-setup rows.

**Amended on 2026-11-23, after data.** Rules A, C and D were amended as the
[design review](https://claude.ai/artifact/S74Ts4ARAnva1rCqqYopcZ) of 2026-11-12 proposed. That review was written from the 11-09
weekly review, before any row for a later setup had been read. Rob chose the amendments in
chat on 2026-11-23 ("All recommended"). By then the reviews of 11-16 and 11-23 had printed
rows for s3 (59 questions) and for four questions from s4 on, so under "Recording verdicts"
below these are changes made after data. They are written as proposed on 11-12 and were not
fitted to those rows, with one exception, stated in rule A: its baseline uses every s1
question on file on 11-23, not only those on file on 11-12. On the 11-23 rows the old and new
wording of each rule give the same verdict: A waits, C does not fire, D waits.

## Why most comparisons can only say "wait"

A question's spot peer score varies by about 25 to 35 points from one question to the next.
At 40 questions a setup's mean is known to about ±5. Telling two setups 5 points apart would
take about 300 questions each, close to the whole season. So peer-score rows can catch only a
large harm this season. Most of the signal is in paired comparisons (forecasters scored on
the same questions) and in process checks (did research arrive, were questions missed).

## The setups

The scorecard's "By setup" rows group each forecast by the setup live when its scored run posted it,
from the dated list in `setups.py`. From s6 on, each forecast's summary names its setup.

| Setup | Live from (UTC) | What changed |
|---|---|---|
| s1 | before s2 | The template-era prompts, Claude Opus only |
| s2 | 2026-10-31 17:53 | The 2026-10-30 prompt and research rules ([#14](https://github.com/robcam55/metaculus-bot/pull/14)). Research lost most of its results until s4 |
| s3 | 2026-11-01 13:17 | GPT-6.1 Sol and Gemini 4 Argon join as members (`EXTRA_FORECASTERS`, [#16](https://github.com/robcam55/metaculus-bot/pull/16)) |
| s4 | 2026-11-04 17:03 | Research tools called directly ([#17](https://github.com/robcam55/metaculus-bot/pull/17)) |
| s5 | 2026-11-09 00:10 | Empty web research waits once for the next run ([#20](https://github.com/robcam55/metaculus-bot/pull/20)) |
| s6 | 2026-12-13 04:13 | Outcome checks, validated answers and the split research trial ([#33](https://github.com/robcam55/metaculus-bot/pull/33)) |
| s7 | 2026-12-17 16:19 | Number curves with smooth tails, live pages up to 25,000 tokens in research, repeated equal answers accepted ([#35](https://github.com/robcam55/metaculus-bot/pull/35)) |
| s8 | 2026-12-23 19:10 | Claude Opus 5.6 in place of Opus 5.5 for the panel's Opus forecasts, and every prompt says when the question opened ([#40](https://github.com/robcam55/metaculus-bot/pull/40), [#41](https://github.com/robcam55/metaculus-bot/pull/41)). From the same hour GPT-6.2 Sol answers in place of GPT-6.1 Sol (`EXTRA_FORECASTERS`) |
| s9 | not merged yet | Claude Sonnet 5.6 in place of Sonnet 5.5 for research, at high effort; its brief names its only two tools (README, the Sonnet 5.6 entry) |

## Rules for every change

1. A rule that fires is a recommendation to Rob. Nothing changes automatically.
2. Below a rule's minimum sample the verdict is "wait", and the setup stays as it is.
3. "Clearly worse" means worse by more than 2 standard errors of the difference. Anything
   inside that is noise, and the verdict is "keep".
4. One forecasting change per area (research, prompts, members, aggregation) per week, so
   each change gets rows of its own.
5. Leaderboard rank and tournament totals never decide a change.
6. Bugs aren't judged by statistics. A missed question, a parsing or units error, or a
   forecast that contradicts its own members gets traced and fixed when it's found.

## Rules for each change

**A. The 2026-10-30 prompt and research rules.** Compare the mean spot peer score of s4 and
later against s1. The s1 baseline is frozen, by tournament, from every s1 question on the four
weekly reviews saved by 2026-11-23: FutureEval +16.0 ± 4.8 over 41 questions, MiniBench
+6.6 ± 2.1 over 118. It is weighted to the tournaments the s4+ questions came from, because
FutureEval's s1 questions scored about 9 points above MiniBench's and the mix would otherwise
move the comparison. The scorecard prints the comparison under "Rule A". The s1 row in its
by-setup table is not the baseline: it covers only the review's window. s2 and s3 are left out
of this comparison because their research lost most of its results, which would blame the
prompts for a research fault. Minimum: 40 resolved questions from s4 on. If s4+ is clearly
worse (with 40 questions, about 10 points below the baseline), look at the by-type rows to
find which rules to back out. Otherwise the verdict is "no large harm seen", not "keep": at 40
questions this comparison cannot see a harm smaller than about 9 points, so it is no evidence
that the rules help.

*Until 2026-11-23 the baseline read "s1 (129 questions, +7.9 ± 2.2 on 2026-11-02)", a 30-day
figure that the 11-09 review already printed as 143 questions at +10.1, and the last verdict
read "keep". On 11-12 the review proposed FutureEval +19.2 ± 5.8 over 30 and the same
MiniBench figure; 11 more FutureEval s1 questions have resolved since.*

**B. Yes/no calibration.** From s2 on, compare the mean forecast with the share that resolved
Yes. Minimum: 40 resolved yes/no questions. If the gap is beyond 2 standard errors of that
share (about 15 points at 40 questions), the "mildest qualifying event" step moves from Later
to Next. Otherwise it stays in Later.

**C. Numeric width.** This rule is also recorded in the README. It counts numeric and
discrete questions from s4 on, one outcome per question: inside when the outcome lies between
the mean of the forecasters' 10th percentiles and the mean of their 90th. A question that
resolved beyond a bound is left out and listed beside the count, because the review holds no
bounds to set a range against. With 20 or more questions, fewer than 75% inside is flagged on
the check-in page. A recommendation needs the count to be so low that a true rate of 80% would
give it less than 1 time in 20: 12 or fewer of 20, 19 of 30, 27 of 40, 34 of 50 (the scorecard
prints the line for the count at hand). The recommendation is then to score a widened curve
on resolved questions first, in the queued test of numeric methods, and put the result to
Rob. The widening line does not go back into the prompt on this rule alone.

*Until 2026-11-23: questions from s2 on, counted per forecaster range, and under 75% of 20
put the widening line back. That line fires about one time in five for a forecaster whose
true rate is 80%. The first setup, which had the widening line, sat at about 76% counted that
way, and the s2 and s3 forecasts were made while research was losing most of its results, the
reason rule A leaves them out. The scorecard still prints the count from s2 on beside it.*

**D. The members (s3 on).** Use the scorecard's paired log score: each model against Opus on
the questions both forecast, and the aggregate against its members. Minimum: 30 paired
questions per model.
- A model clearly worse than Opus is dropped or replaced.
- A model level with Opus stays. Being different from Opus is what helps the average.
- If the aggregate is clearly worse than Opus alone, the aggregation gets re-examined. "Opus
  alone" is what the bot would have posted from its Opus forecasts only: their median for
  yes/no, their mean per option for multiple choice. The scorecard prints it as "Posted
  aggregate − ...-only aggregate". (The row and this definition were added on 2026-11-23;
  before then no row showed this comparison.)

These rows cover yes/no and multiple-choice questions only. Number questions, about 45% of
the total, have no member rows yet. The s3 pairs come from the days when research was losing
most of its results, so the scorecard prints each row again for s4 on, and a verdict says
which rows it rests on. (Both sentences added on 2026-11-23.)

**E. Adding Fable 5.1.** Metaculus's house-bot totals don't decide this (rule 5), and there
are no paired rows for a model the bot doesn't run. Wait until rule D has its 30 paired
questions for the current members, so two member changes don't overlap. Then the choice for
Rob is a trial setup in which Fable replaces one Opus forecast, judged by rule D against the
remaining Opus forecasts. It costs about $0.16 more a question.

**F. The research tools (s4 on).** Peer score doesn't judge research tools; the research
watch does. Keep direct tools while the watch stays below its alert (6 degraded in the last
12 reports). If it trips, follow the README's backing-out steps.

**G. The empty-report wait (s5 on).** Count, from the run pages, how many questions waited and
whether their second try found web research. Minimum: 6 waits.
- Keep it while the second try finds web research at least half the time and no question is
  missed because of a wait.
- If 4 or more of the first 6 second tries also come back empty, the wait isn't helping. The
  choice for Rob is then a trial of the older tool versions (`basic:5`) on bot-testing-area.
- A question missed because of a wait is a bug (rule 6).

**H. Kinds of question.** The kinds table is descriptive. At a dozen questions per kind, a
gap under about 12 points is noise. No change is made from one kind's row alone.

**I. The s7 fixes.** Claude's proposal of 2026-12-17, written before any s7 forecast; Rob
hasn't ratified it. s7 changes two areas at once (aggregation and research), so the by-setup
row can't tell them apart, and at about a point a question it couldn't see either. It is also
the second research change within a week (s6 went live on 2026-12-13), an exception to rule 4:
the plan Rob approved on 2026-12-17 had it ship that week.
- The number curve has a paired test. For 33 number questions that had closed but not resolved
  on 2026-12-17 (they resolve 12-24 to 01-01), the posted curve and the curve the new code
  draws from the same answers were saved first, in `forward/curve/` of the December audit's
  folder on Rob's PC (SHA-256 `e2620176a8d6efe0` posted, `d0dd8a4bd1b2284e` new). When all 33
  have resolved, score both, once (50 x ln of the ratio). If the new curve is clearly worse
  (rule 3), recommend the package's tails back, but not its whole method: the straight lines in
  `_cdf_at` also repair a fault (README, s7). Otherwise the verdict is "no large harm seen",
  not "keep": 33 questions can't see a loss under about 4 points.
- Live pages are judged by two counts from the research reports, not by peer score. First,
  the page opens that failed, from each report's own tally in the Spend line (22 of 92 under
  s6, 83 of 279 since s4). If 36 or more of the first 90 under s7 fail, recommend stored copies
  back. Second, the reports that say a page they opened came back as an old copy (8 of 73 under
  s6, 17 of 161 before). 2 or fewer of the first 60 would show the change works; Wikipedia,
  which still came back as a copy four days old in the Test Bot, doesn't count.
  `RESEARCH_WEB_FETCH=false` stops page opens at once; stored copies come back only by a code
  change (the `use_cache` line).
- The split research trial runs on through s7. Both halves get the new page reader, and the
  targeted half opens more pages, so read its result for s6 and s7 questions apart, or start
  its window again at s7.
- The repeated answers and the alert are bug fixes (rule 6).

**J. The second forecaster (`agent_forecaster.py`).** Claude's proposal of 2026-12-17, written
before its trial; Rob hasn't ratified it. Whether its forecasts count is his decision. These
rules say what to tell him.
- The trial: 20 FutureEval and MiniBench questions that had closed and not resolved, in one run
  of the Test Bot with `blend:both`, with nothing posted (README, "Second forecaster"). If its
  forecasts are to count, then with the same kind. Recommend going on if at least 18 were
  answered and none ran past its time limit without being stopped. The run page gives both. Its
  scores don't decide this: 20 questions can't see a gain of 3 points. (The first version of this
  rule, of the same day, had it run beside the panel on 20 live questions. That was dropped
  before it ran: Metaculus asks bot makers not to test on open questions.)
  **Result, 2026-12-17 ([run](https://github.com/robcam55/metaculus-bot/actions/runs/50134525044)):
  20 of 20 answered, none past its limit (the slowest took 149 seconds), $0.70 each. By this
  rule: recommend going on.**
- That trial ran on Opus 5.5, and since s8 this forecaster runs on Opus 5.6. So before its
  forecasts count, repeat it small: 10 closed questions in one run, the same way. Recommend going
  on if at least 9 are answered, none runs past its limit and the average is at most $1.25 a
  question. (Added on 2026-12-23, before it had answered anything on Opus 5.6.)
  **Result, 2026-12-23 ([run](https://github.com/robcam55/metaculus-bot/actions/runs/51407309451)):
  10 of 10 answered, none past its limit (the slowest took 47 seconds), $0.74 each. By this
  rule: recommend going on.**
- What it costs is for Rob to weigh, so give it to him by the month: the trial's average times
  170 questions, or 240 in a month with three MiniBench rounds, on top of the $70 or $99 the
  other Claude calls cost. If the average is above $1.25 a question, show him smaller limits and
  their cost beside it. At the repeat's $0.74 that is about $125 or $177 more, so about $195 or
  $275 in all.
- The sealed test of 2026-12-17: 72 questions answered by the audit's own agents, on Opus 5.5,
  before any of them resolved (`forward/PROTOCOL.md` in the December audit's folder on Rob's
  PC). Recommend against the blend only if the even average scores clearly worse than what the
  bot posted (rule 3). About 60 are due to resolve by 12-26, so the reading on 12-27 is partial,
  and the final one comes after 2027-01-08. The audit's agents could load web data straight into
  their code, and did on 61 of the 72. This forecaster's code can open pages only with `:both`,
  and then only through the page tool, so it may do less well than that score. The bot's panel
  was on Opus 5.5 then. So on the 69 questions that are also in rule K's forward test, read a
  second figure beside it: the even average with the Opus 5.6 panel, minus that panel alone.
- The trial's answers are saved in the same folder, under `trial/`. Where its questions are also
  in the sealed test, the two can be put side by side to see whether this forecaster answers like
  those agents. Its own score proves nothing: it ran after the questions had closed, so it could
  read later news.
- Once its forecasts count, they get a setup of their own (rule 4). Read the "Second forecaster"
  table, which pairs the even average with the panel on the same questions, at 60 and again at
  120 questions. Recommend turning it off only if the average is clearly worse. A gain of 3
  points won't show at 60, where the difference is known to about ±2.5.
- The by-setup rows and the leaderboard don't decide it (rule 5).
- The split research trial compares posted scores, and half of a blended forecast isn't the
  panel's. So the weekly split table leaves blended questions out, and gets next to no new ones
  once the blend is on.
- Rules A to D judge the panel. So the scorecard leaves blended questions out of A's rows, out of
  B's row for s2 on and out of D's rows for the posted aggregate, and C and the rest of D read the
  panel's own forecasts. The row of the blend's own setup has them.

**K. Opus 5.6 (s8).** Claude's proposal of 2026-12-23, written before any s8 forecast. Rob's yes
to the switch that day ("Test, then merge") took it in, on Claude's reading. A replay of 152 past questions put two Opus 5.6 forecasts 4.5 points a
question above two of Opus 5.5 (standard error 1.4), and the panel 2.5 higher (0.7). Claude
expects about 1.5 live (README, the Opus 5.6 entry). The by-setup row can't confirm a gain of
that size, which would take thousands of questions, more than a season has, so it doesn't decide
this. A test sealed before the outcomes checks the gain, and the rest watches what can go wrong.
- The forward test. On 2026-12-23 two Opus 5.6 forecasts were written and sealed for 91 questions
  that had closed and not resolved, each from the research report the live run used
  (`opus56/forward56/` in the December audit's folder on Rob's PC). Score them against the live
  run's first two Opus 5.5 forecasts on 12-27 (partial) and 2027-01-10 (final). Recommend going
  back to Opus 5.5 only if Opus 5.6 is clearly worse (rule 3). The standard error should be about
  1.8 on all 91, so the test can show a gain of 4 points but not one of 2.
- Lost forecasts. Normal is none: under s7 0 of 75 were lost. Under s6 it was 5 of 219, all to a
  fault that s7 fixed, and two of them on one question, which then waited for the next run. A
  question that loses two or more of its three Opus forecasts, to refusals, cutoffs or answers
  that can't be read, gets traced when it's found (rule 6). If that happens on two of the first 60
  questions, recommend Opus 5.5 until the cause is fixed.
- Refusals. Opus 5.5 answers in place of a refusal, so none is lost, and the "Model:" line still
  says Opus 5.6. Count the forecasts whose first line says that Opus 5.6 refused, and leave their
  questions out of any comparison of the two versions. If it refuses on more than 6 of the first
  60 questions, tell Rob on which subjects.
- Cost: the three Opus forecasts' dollars a question, from the Spend lines ($0.195 over 25
  questions under s7). If the first 30 questions average over half as much again, tell Rob, with
  the monthly figure. The panel's total won't do: GPT and Gemini were silent under s7, and cost
  about $0.15 a question when they answer.
- An exception to rule 4. Opus 5.6 and GPT-6.2 Sol are both changes of members, made in one week
  on Rob's yes. The by-setup row can't tell them apart. The "Marginal contribution by model"
  table can, because it compares members on the same questions.
- Rows that change meaning. The scorecard prints rule D's table once for each version of Opus, so
  the pairs start again at s8. The rows "from s4 on" and "from s2 on" in rules A to C take s8 in,
  and rule I's counts run on through it: s8 changes neither the curves nor how research runs,
  though the research prompt gives the opening date too.

**L. Sonnet 5.6 for research (s9).** Claude's proposal of 2026-12-23, written before any s9
forecast; Rob hasn't ratified it. On 24 closed questions its reports held 61% of the deciding
facts with a current value, against 53% for Sonnet 5.5 (standard error of the difference 6
points). No score can confirm so small a change, and s9 goes live with s8 or soon after it, so
the by-setup row doesn't decide this.
- Lost research. The research watch opens an issue when 6 of the last 12 reports are degraded. If
  it does within the first 40 questions under s9, recommend Sonnet 5.5 until the cause is found
  (rule 6).
- Cost. The research call averaged $0.21 over 25 questions under s7, and $0.40 on Sonnet 5.6 in
  the Test Bot's run of 2026-12-23. If the first 30 under s9 average more than $0.60, tell Rob, with
  the monthly figure. (Changed on 2026-12-23, before any s9 forecast. The first version said $0.32,
  from an estimate that the run showed to be too low.)
- The facts. Judge the next change to research the way this one was judged: on about 40 questions
  that have just closed, is each deciding fact in the report, and is its value current? That needs
  no outcomes, so it takes days, not months.
- Rows that change meaning. Rule I's count of failed page opens stops at s8, because another model
  now chooses what to open. Its curve half runs on. Both halves of the split trial get the new
  model, so read that trial's result for s9 questions apart.

## Recording verdicts

Each Monday's review gives each rule a verdict: keep, revert or wait. Each verdict comes with
the numbers behind it and goes on Rob's check-in page. Changing a rule after its data has been
read requires saying so, and why, in this file's history.
