# What each model leans on, 2026

Made by `python -m matchup.importance`; do not edit. Every KPI is in [model_importances.csv](model_importances.csv), and [models.md](models.md) says how to read this.

## Player

| Projects | Top 8 KPIs, share of the model |
| --- | --- |
| attempts | Expected snap share 25%, Team's projected passes 10%, Player's past completions 10%, Player's past pass attempts 8%, Team's expected points 5%, Player's past snap share 4%, Team's projected rushes 3%, Player rating 3% |
| carries | Rush share times team volume 51%, Rush share among those playing 37%, Player's past rushes 6%, Player's past share of team rushes 3%, Rush share his place usually gets 1%, Position 1%, Career games 0%, Player's past snap share 0% |
| completions | Expected snap share 24%, Player's past completions 17%, Team's projected passes 9%, Team's expected points 8%, Player's past pass attempts 4%, What the opponent allows the position 4%, Player's past snap share 3%, Player skill (behind the rating) 3% |
| defender interceptions | Position 27%, Expected snap share 20%, Player's past passes defended 14%, Player's past snap share 11%, Player's past interceptions 5%, What the opponent allows the position 2%, Player skill (behind the rating) 2%, Opponent: Running backs strength 1% |
| defender pass defended | Player's past passes defended 40%, Expected snap share 29%, Position 14%, Player's past snap share 5%, What the opponent allows the position 2%, Snap order at the position 1%, Player skill (behind the rating) 1%, Career games 1% |
| defender sacks | Player's past quarterback hits 58%, Player's past sacks 11%, Position 8%, Expected snap share 8%, What the opponent allows the position 2%, Player's past snap share 2%, Opponent: Offensive line strength 1%, Preseason rating 1% |
| defender tackles for loss | Player's past tackles for loss 48%, Expected snap share 20%, Position 12%, Player's past snap share 3%, What the opponent allows the position 2%, Snap order at the position 2%, Player's past tackles 2%, Player skill (behind the rating) 2% |
| fg made | Expected snap share 14%, Player's past field goals tried 7%, Player's past field goals made 7%, What the opponent allows the position 6%, Expected margin 5%, Playoff chances at stake 5%, Team's projected rushes 4%, Opponent's expected points 4% |
| passing interceptions | What the opponent allows the position 7%, Player's past interceptions thrown 7%, Player's past pass attempts 7%, Player's past snap share 7%, Coach's pass lean 6%, Team's projected rushes 5%, Opponent: Safeties strength 5%, Career games 4% |
| passing tds | Team's expected points 29%, Player skill (behind the rating) 7%, Expected snap share 6%, Player's past passing touchdowns 6%, Player's past passing yards 4%, Player's past snap share 3%, What the opponent allows the position 3%, Coach's pace 3% |
| passing yards | Team's expected points 16%, Expected snap share 15%, Player's past passing yards 10%, Team's projected passes 5%, Player's past completions 4%, What the opponent allows the position 4%, Player skill (behind the rating) 4%, Team's projected rushes 4% |
| pat made | Team's expected points 30%, Expected margin 10%, Expected snap share 10%, Player's past extra points made 7%, Quarterback skill 6%, What the opponent allows the position 5%, Career games 3%, Offensive line strength 3% |
| receiving tds | Target share times team volume 31%, Expected snap share 13%, Target share among those playing 12%, Player's past receiving yards 8%, Player's past receiving touchdowns 4%, Target share his place usually gets 4%, Player's past air yards 4%, Team's expected points 3% |
| receiving yards | Target share times team volume 42%, Target share among those playing 21%, Player's past receiving yards 12%, Expected snap share 6%, Target share his place usually gets 3%, Player's past air yards 2%, Team's expected points 1%, What the opponent allows the position 1% |
| receptions | Target share times team volume 57%, Target share among those playing 23%, Player's past receptions 8%, Target share his place usually gets 4%, Expected snap share 3%, Player rating 1%, Player skill (behind the rating) 0%, What the opponent allows the position 0% |
| rushing tds | Rush share among those playing 34%, Rush share times team volume 29%, Player's past rushes 10%, Player's past share of team rushes 5%, Player's past rushing yards 4%, Player's past rushing touchdowns 3%, Expected snap share 2%, What the opponent allows the position 1% |
| rushing yards | Rush share times team volume 53%, Rush share among those playing 25%, Player's past rushing yards 7%, Rush share his place usually gets 1%, What the opponent allows the position 1%, Player's past rushes 1%, Expected snap share 1%, Team's projected rushes 1% |
| sacks suffered | Player's past sacks taken 19%, Expected snap share 9%, Opponent: Interior line strength 7%, Offensive line strength 6%, Opponent: Edge rushers strength 5%, Player's past pass attempts 5%, What the opponent allows the position 5%, Player's past snap share 4% |
| tackles | Expected snap share 52%, Player's past tackles 31%, Position 8%, Player's past snap share 3%, Snap order at the position 2%, Depth chart place 1%, Injury report status 1%, What the opponent allows the position 0% |
| targets | Target share times team volume 59%, Target share among those playing 25%, Target share his place usually gets 4%, Player's past targets 4%, Expected snap share 2%, Player's past receptions 2%, Player's past snap share 0%, Player rating 0% |

## Snaps

| Projects | Top 8 KPIs, share of the model |
| --- | --- |
| expected snap share | Snap share last game 54%, Player's past snap share 20%, Snap share two games ago 6%, Injury report status 6%, Depth chart place 4%, Practice status 2%, Snap order at the position 1%, How often he plays 1% |

## Team, no betting line

| Projects | Top 8 KPIs, share of the model |
| --- | --- |
| attempts | Offense form: passing more than expected 6%, Offense form: dropbacks per game 5%, Coach's pass lean 4%, Offense form: points added per run 3%, Offense form: plays per game 3%, Quarterback against the ones behind the form 3%, Defense form: dropbacks per game 2%, Opponent: Cornerbacks strength 2% |
| carries | Offense form: passing more than expected 6%, Offense form: points added per run 4%, Offense form: dropbacks per game 4%, Coach's pass lean 4%, Offense form: success rate 2%, Opponent: Defense form: points added per run 2%, Offensive line strength 2%, Opponent: Defense form: passing more than expected 2% |
| completions | Offense form: passing more than expected 6%, Offense form: dropbacks per game 5%, Coach's pass lean 3%, Quarterback against the ones behind the form 3%, Rain 3%, Opponent: Cornerbacks strength 3%, Receivers strength 3%, Offense form: points added per run 3% |
| first downs | Offense form: success rate 4%, Opponent: Defense form: success rate 4%, Quarterback strength 4%, Home field 3%, Quarterback against the ones behind the form 3%, Opponent: Defense form: points added per pass 3%, Rain 2%, Coach's fourth-down nerve 2% |
| passing interceptions | Defense form: points 3%, Quarterback strength 2%, Defense form: dropbacks per game 2%, Defense form: points added per run 2%, Opponent: Offense form: plays per game 2%, Opponent: Edge rushers strength 2%, Offense form: success rate 2%, Opponent: Quarterback lost to injury 2% |
| passing tds | Quarterback strength 4%, Quarterback against the ones behind the form 4%, Offense form: passing more than expected 3%, Home field 3%, Receivers strength 3%, Rain 3%, Coach's pass lean 3%, Interior line strength 2% |
| passing yards | Quarterback against the ones behind the form 4%, Offense form: passing more than expected 4%, Receivers strength 4%, Rain 3%, Opponent: Cornerbacks strength 3%, Wind over 10 mph 3%, Quarterback strength 3%, Opponent: Defense form: points added per pass 2% |
| penalty yards | Home field 4%, Cold below 40 F 3%, Playoff chances at stake 3%, Playoff game 3%, Quarterback against the ones behind the form 3%, Snow 2%, Edge rushers strength 2%, Playoff odds 2% |
| points | Home field 5%, Quarterback strength 4%, Quarterback against the ones behind the form 3%, Rain 3%, Offense form: points 3%, Wind over 10 mph 2%, Receivers strength 2%, Offense form: success rate 2% |
| rushing tds | Offense form: points added per run 4%, Home field 4%, Coach's fourth-down nerve 3%, Snow 3%, Opponent: Interior line strength 3%, Offense form: dropbacks per game 3%, Offensive line strength 3%, Coach's pace 3% |
| rushing yards | Offense form: points added per run 5%, Offense form: passing more than expected 4%, Coach's pass lean 4%, Opponent: Defense form: points added per run 4%, Offense form: dropbacks per game 3%, Receivers strength 3%, Opponent: Defense form: success rate 3%, Offense form: success rate 2% |
| sacks suffered | Offensive line strength 6%, Opponent: Interior line strength 5%, Opponent: Edge rushers strength 4%, Inexperienced quarterback 4%, Offensive line lost to injury 3%, Cornerbacks strength 3%, Opponent: Coach's pace 3%, Cornerbacks lost to injury 2% |
| total yards | Quarterback strength 4%, Quarterback against the ones behind the form 4%, Home field 3%, Offense form: success rate 3%, Opponent: Interior line strength 3%, Wind over 10 mph 3%, Offense form: points 3%, Rain 3% |
| turnovers | Quarterback strength 3%, Opponent: Offense form: plays per game 3%, Opponent: Quarterback lost to injury 3%, Defense form: points 2%, Opponent: Tight ends strength 2%, Defense form: dropbacks per game 2%, Inexperienced quarterback 2%, Opponent: Coach's pace 2% |

## Team, with betting line

| Projects | Top 8 KPIs, share of the model |
| --- | --- |
| attempts | Offense form: passing more than expected 5%, Offense form: dropbacks per game 5%, Coach's pass lean 4%, Betting line: opponent points 3%, Offense form: points added per run 3%, Betting line: team points 3%, Offense form: plays per game 3%, Defense form: dropbacks per game 2% |
| carries | Offense form: passing more than expected 6%, Betting line: opponent points 5%, Offense form: points added per run 4%, Coach's pass lean 4%, Offense form: dropbacks per game 3%, Receivers strength 2%, Opponent: Defense form: passing more than expected 2%, Opponent: Defense form: points added per run 2% |
| completions | Offense form: passing more than expected 5%, Betting line: team points 5%, Offense form: dropbacks per game 5%, Coach's pass lean 3%, Rain 3%, Offense form: points added per run 3%, Opponent: Cornerbacks strength 3%, Quarterback against the ones behind the form 2% |
| first downs | Betting line: team points 10%, Offense form: success rate 4%, Opponent: Defense form: success rate 4%, Quarterback strength 3%, Quarterback against the ones behind the form 3%, Rain 2%, Coach's fourth-down nerve 2%, Home field 2% |
| passing interceptions | Betting line: opponent points 4%, Defense form: dropbacks per game 3%, Defense form: points 2%, Defense form: points added per run 2%, Quarterback strength 2%, Receivers strength 2%, Defense form: success rate 2%, Opponent: Edge rushers strength 2% |
| passing tds | Betting line: team points 9%, Quarterback strength 3%, Quarterback against the ones behind the form 3%, Offense form: passing more than expected 3%, Rain 3%, Coach's pass lean 3%, Interior line strength 3%, Receivers strength 2% |
| passing yards | Betting line: team points 7%, Offense form: passing more than expected 4%, Receivers strength 3%, Rain 3%, Quarterback against the ones behind the form 3%, Opponent: Cornerbacks strength 3%, Wind over 10 mph 3%, Betting line: opponent points 2% |
| penalty yards | Home field 3%, Cold below 40 F 3%, Playoff chances at stake 3%, Playoff game 3%, Edge rushers strength 3%, Quarterback against the ones behind the form 2%, Snow 2%, Betting line: opponent points 2% |
| rushing tds | Betting line: team points 5%, Offense form: points added per run 4%, Coach's fourth-down nerve 3%, Snow 3%, Home field 3%, Offense form: dropbacks per game 3%, Opponent: Interior line strength 3%, Offensive line strength 2% |
| rushing yards | Offense form: points added per run 5%, Offense form: passing more than expected 4%, Coach's pass lean 4%, Opponent: Defense form: points added per run 4%, Betting line: team points 4%, Offense form: dropbacks per game 3%, Receivers strength 3%, Betting line: opponent points 3% |
| sacks suffered | Offensive line strength 6%, Opponent: Interior line strength 4%, Inexperienced quarterback 4%, Opponent: Edge rushers strength 4%, Betting line: team points 3%, Offensive line lost to injury 3%, Cornerbacks strength 3%, Opponent: Coach's pace 3% |
| total yards | Betting line: team points 10%, Offense form: success rate 3%, Quarterback against the ones behind the form 3%, Wind over 10 mph 3%, Quarterback strength 3%, Opponent: Interior line strength 3%, Rain 3%, Opponent: Tight ends strength 2% |
| turnovers | Betting line: opponent points 4%, Quarterback strength 3%, Betting line: team points 3%, Opponent: Offense form: plays per game 2%, Opponent: Tight ends strength 2%, Defense form: dropbacks per game 2%, Opponent: Quarterback lost to injury 2%, Opponent: Coach's pace 2% |
