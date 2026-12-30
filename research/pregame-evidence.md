# What can be recovered before kickoff? 2026 NFL Week 16

| Evidence | Games |
| --- | ---: |
| Final score and review joined by game ID | 16/16 |
| Saved projection dated before scheduled kickoff, with the same timestamp and projected points in the final site row and review | 15/16 |
| Exact frozen projection in a site data push before scheduled kickoff | 12/16 |
| Exact frozen projection in a pregame public push across the site and model repositories | 13/16 |
| Rebuilt review | 1/16 |

## Cincinnati at Indianapolis

The NFL schedule input provides the nflverse `game_id`, team sides and Eastern kickoff. The site and review both carry `2026_16_CIN_IND`. The stored kickoff is Dec 26 at 16:30 Eastern (21:30 UTC). This is the scheduled time in the archive. [Schedule reader][schedule] · [nflverse field definitions][fields]

| Observation | UTC | Record |
| --- | --- | --- |
| Earlier matchup projection | Dec 25 12:33:48 | Cincinnati 27.4–22.3, Indianapolis spread −7.5. [Earlier site snapshot][early] |
| Revised matchup projection | Dec 26 20:00:22 | Cincinnati 27.5–22.3, Indianapolis spread −9.5. [Pregame site row][pregame] · [Saved row][cinsaved] |
| Public site data push and Pages deployment | Dec 26 20:01:58 and 20:02:04 | The workflow pushed the snapshot and successfully deployed before the scheduled 21:30 kickoff. [Publish run][cinrun] |
| Review generated | Dec 29 13:57:30 | Same projection and game-level `made`, `source: saved`, with a final score of Cincinnati 41–23. The review calls the miss “Ordinary variance.” [Review][review] |
| Completed week snapshot built | Dec 29 21:21:44 | Same forecast and timestamp with `status: final` and the same final score as the review. [Final week][final] · [Frozen projections][saved] |

The review recomputes win probability from the margin, so its Indianapolis probability (0.345) differs from the site value (0.346). The freeze preserves the projection through later runs, while the review adds actuals and its own derived fields. [Freeze and site status][freeze] · [Review calculation][calc]

## Source inventory and count

Start with the completed [week][final], [frozen projections][saved] and [reviews][review] at data commit `6294009`. Index each `games` array by `id`. Check team sides, kickoff, and site `score` against review `actual`. For the 15 saved cases, check that the frozen row has `started: false`, its game-level `made` is strictly earlier than scheduled kickoff, and its timestamp and each side's `own_points` match the final site row and review projection. Interpret naive `kickoff` as America/New_York. The week envelope's `made` dates the file build. The current branch head at inspection already showed Week 17 in `week.json`, so use the pinned Week 16 snapshot. [Current branch snapshot][head] · [Review eligibility][eligible]

For the 12 site cases, check the full decoded saved row for equality against the frozen row and check that the corresponding site row was upcoming with the same `made` and own points. The push log supplies a GitHub-recorded time for each exact revision. Game IDs below use the prefix `2026_16_`.

| Data push UTC | Game ID suffixes | Evidence |
| --- | --- | --- |
| Dec 26 20:01:58 | CIN_IND | [Saved rows][cinsaved] · [Run][cinrun] |
| Dec 27 00:15:02 | WAS_MIN | [Saved rows][wassaved] · [Run][wasrun] |
| Dec 27 17:30:58 | ARI_NO, CAR_PIT, CLE_BAL, LAC_MIA, NE_NYJ, TB_ATL | [Saved rows][earlygames] · [Run][earlyrun] |
| Dec 27 20:44:05 | TEN_LV, SF_KC | [Saved rows][lategames] · [Run][laterun] |
| Dec 28 00:58:20 | JAX_DAL | [Saved rows][jaxsaved] · [Run][jaxrun] |
| Dec 28 22:43:07 | NYG_DET | [Saved rows][nygsaved] · [Run][nygrun] |

- `BUF_DEN` adds one exact public model row. GitHub PushEvent `31428178814` placed that version in the model repository on Dec 25 at 11:57:37 UTC, before its 21:30 kickoff. GitHub's Events API only retains recent events. [Model row][bufrow] · [Events API][events]
- `GB_CHI` and `LA_SEA` have eligible game-level timestamps and matching saved reviews. An LA–SEA model commit dated before kickoff carries the exact frozen row. The push and deploy evidence inspected did not establish pregame public arrival for either frozen version. [LA–SEA model row][larow] · [December 26 site snapshot][early]
- `HOU_PHI` had a scheduled kickoff of Dec 25 01:15 UTC. Its retained projection is dated 03:29:54 UTC, the site exposes a final score with `made: null`, and the review uses `source: rebuilt` with `made: null`. A rebuilt review can use the closing line and measured kickoff weather. [Saved projections][saved] · [Final week][final] · [Review][review] · [Review limits][limits]

The evidence recovers saved outputs and selected public revisions. The weekly publication workflow can amend the data commit, which is why the old SHAs and run logs matter. The files cannot establish the complete revision sequence, the first time a fan saw a projection, the exact upstream inputs and their observation times, or a bit-for-bit replay of the model. [Workflow][workflow] · [Schedule refresh][schedule]

[schedule]: https://github.com/theedgepredictor/nfl-model-store/blob/c313e56b0e267f5d6b9009943c2b0397592d8ba5/matchup/data.py#L44-L98
[fields]: https://nflverse.com/dictionary/#schedules
[early]: https://github.com/theedgepredictor/theedgepredictor.github.io/blob/e70ec654822bce17d344e0894930634a27bd5033/football/nfl/week.json
[pregame]: https://github.com/theedgepredictor/theedgepredictor.github.io/blob/a9e3bc9c2bed1fa0054dac3d2bcd56a5adc19969/football/nfl/week.json
[cinsaved]: https://github.com/theedgepredictor/theedgepredictor.github.io/blob/a9e3bc9c2bed1fa0054dac3d2bcd56a5adc19969/saved/2026_16.json
[cinrun]: https://github.com/theedgepredictor/theedgepredictor.github.io/actions/runs/52000434004
[review]: https://github.com/theedgepredictor/theedgepredictor.github.io/blob/629400925d5937f34a04eea556c3039541545d2a/football/nfl/game_reviews/2026_16.json
[final]: https://github.com/theedgepredictor/theedgepredictor.github.io/blob/629400925d5937f34a04eea556c3039541545d2a/football/nfl/week.json
[saved]: https://github.com/theedgepredictor/theedgepredictor.github.io/blob/629400925d5937f34a04eea556c3039541545d2a/saved/2026_16.json
[freeze]: https://github.com/theedgepredictor/nfl-model-store/blob/c313e56b0e267f5d6b9009943c2b0397592d8ba5/webdata/files.py#L38-L61
[calc]: https://github.com/theedgepredictor/nfl-model-store/blob/c313e56b0e267f5d6b9009943c2b0397592d8ba5/review/run.py#L49-L58
[eligible]: https://github.com/theedgepredictor/nfl-model-store/blob/c313e56b0e267f5d6b9009943c2b0397592d8ba5/review/tables.py
[head]: https://github.com/theedgepredictor/theedgepredictor.github.io/blob/175b453b8e7ce241ac58e30a88e2df6ab2271104/football/nfl/week.json
[wassaved]: https://github.com/theedgepredictor/theedgepredictor.github.io/blob/6426c5e22b53741f02848a88fde50889d460b1cf/saved/2026_16.json
[wasrun]: https://github.com/theedgepredictor/theedgepredictor.github.io/actions/runs/52029355203
[earlygames]: https://github.com/theedgepredictor/theedgepredictor.github.io/blob/4eb23a139017c747a749c4e83d8892b8e76655af/saved/2026_16.json
[earlyrun]: https://github.com/theedgepredictor/theedgepredictor.github.io/actions/runs/52144665968
[lategames]: https://github.com/theedgepredictor/theedgepredictor.github.io/blob/ca22dc4baa382855afbfe1ce7c33d5604ed98e4a/saved/2026_16.json
[laterun]: https://github.com/theedgepredictor/theedgepredictor.github.io/actions/runs/52167863830
[jaxsaved]: https://github.com/theedgepredictor/theedgepredictor.github.io/blob/95c43cb3f6129da4b6500be3d2521e5e341a5ee0/saved/2026_16.json
[jaxrun]: https://github.com/theedgepredictor/theedgepredictor.github.io/actions/runs/52197885378
[nygsaved]: https://github.com/theedgepredictor/theedgepredictor.github.io/blob/34952da4821fe803a9c66d333428dd4d026397b0/saved/2026_16.json
[nygrun]: https://github.com/theedgepredictor/theedgepredictor.github.io/actions/runs/52400394439
[bufrow]: https://github.com/theedgepredictor/nfl-model-store/blob/99daebaaf1cd47bfab989345d12a408720dd4e6a/data/matchup_projections/2026_16.json
[events]: https://api.github.com/repos/theedgepredictor/nfl-model-store/events?per_page=100
[larow]: https://github.com/theedgepredictor/nfl-model-store/blob/a9263aceac0368a13ccb75e93c3adc49238e03b5/data/matchup_projections/2026_16.json
[limits]: https://github.com/theedgepredictor/nfl-model-store/blob/c313e56b0e267f5d6b9009943c2b0397592d8ba5/review/README.md#L56-L61
[workflow]: https://github.com/theedgepredictor/theedgepredictor.github.io/blob/898484494e85104c2eadc10e6c2c82da163085d2/.github/workflows/publish.yml
