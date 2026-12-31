-- The fair view: the same two teams, once at each home, no more than 365 days apart.
-- Averaging the two home goal differences cancels the gap in team strength.
--
-- This is a "gaps and islands" problem. A run of meetings continues while the host
-- alternates and the gap is short. Inside a run, matches 1+2, 3+4, ... form pairs,
-- so no match is ever used twice.
DROP TABLE IF EXISTS return_fixtures;
CREATE TABLE return_fixtures AS
WITH home_games AS (
    SELECT
        *,
        MIN(home_team, away_team) || ' v ' || MAX(home_team, away_team) AS opponents
    FROM matches
    WHERE neutral = 0
),
with_previous AS (
    SELECT
        *,
        LAG(home_team) OVER w AS previous_host,
        LAG(date) OVER w AS previous_date
    FROM home_games
    WINDOW w AS (PARTITION BY opponents ORDER BY date, match_id)
),
runs AS (
    SELECT
        *,
        SUM(
            CASE
                WHEN previous_host IS NULL
                  OR previous_host = home_team
                  OR julianday(date) - julianday(previous_date) > 365
                THEN 1 ELSE 0
            END
        ) OVER (PARTITION BY opponents ORDER BY date, match_id) AS run_id
    FROM with_previous
),
numbered AS (
    SELECT
        *,
        ROW_NUMBER() OVER (PARTITION BY opponents, run_id ORDER BY date, match_id) AS position
    FROM runs
)
SELECT
    a.opponents,
    a.match_id AS first_match_id,
    b.match_id AS second_match_id,
    a.date AS first_date,
    b.date AS second_date,
    a.decade,
    a.year,
    CASE WHEN a.match_type = b.match_type THEN a.match_type ELSE 'Mixed' END AS match_type,
    a.goal_diff AS first_home_goal_diff,
    b.goal_diff AS second_home_goal_diff,
    (a.goal_diff + b.goal_diff) / 2.0 AS home_advantage_goals
FROM numbered AS a
JOIN numbered AS b
  ON  b.opponents = a.opponents
  AND b.run_id = a.run_id
  AND b.position = a.position + 1
WHERE a.position % 2 = 1;
