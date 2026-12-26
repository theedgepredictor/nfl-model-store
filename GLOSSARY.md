# NFL Model Store

Forecasts of NFL games and players, and the models and files behind them.

## Language

### Games

**Line**:
The betting market's spread and total for a game.
_Avoid_: Vegas odds

**Own number**:
The points and winner forecast made without the **Line**.

**Matchup projection**:
The forecast for one game, saved before kickoff: player **Ratings** (except kickers), projected stat lines (except offensive linemen), team stats, points and the winner.
_Avoid_: Prediction

**Started game**:
A game that has kicked off. Its saved **Matchup projection** never changes and it is not scored if first saved after kickoff.

### Players and teams

**Skill**:
A player's hidden level in his position's own measure, updated after every game.

**Rating**:
A player's 0 to 99 standing against the same position that week, read from **Skill**.
_Avoid_: Madden rating, when meaning ours

**Launch rating**:
The rating Madden gives a player before a season. An estimated one counts as missing.
_Avoid_: Madden

**Expected snaps**:
The share of his unit's snaps a player is expected to play.

**Unit**:
One position group of a team, weighted by **Expected snaps**.

**Team form**:
A team's offense and defense level going into a game, allowing for who it played.

**Factor**:
A named group of inputs about a game, such as weather or coaching, whose worth is measured by leaving it out.

### Season, reviews and Play Value

**Season chances**:
A team's chance of the playoffs, division, first seed, conference and Super Bowl, counted over many simulated seasons.
_Avoid_: Playoff odds, when meaning ours

**Range**:
The low and high meant to hold a projected number in 80% of games.

**Game review**:
A finished game's actual results against its projection, with the causes of the miss.

**Rebuilt projection**:
A projection remade after its game. Not part of the live record.

**Play Value**:
A team's offense, defense and special teams rating from single plays, against an average team.

### Model registry

**Win percentage model**:
A model of the chance that the away team wins.

**Experiment**:
One thing being predicted, holding its **Runs**.

**Run**:
One way of building an **Experiment**'s model, such as the baseline.

**Registered model**:
The saved best model of a **Run**, with its settings.

**Inference report**:
A season's games with win chances from Elo and both **Runs**, plus the Vegas pick from the spread, without results.

**Evaluation report**:
The **Inference report** with each game's result, a correct pick flag for each system and absolute errors for Elo and both **Runs**.
