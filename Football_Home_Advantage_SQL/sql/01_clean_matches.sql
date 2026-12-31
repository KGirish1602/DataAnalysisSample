-- One row per match, with goal difference, decade and match type added.
DROP TABLE IF EXISTS matches;
CREATE TABLE matches AS
SELECT
    ROW_NUMBER() OVER (ORDER BY date, source_row) AS match_id,
    date,
    CAST(strftime('%Y', date) AS INTEGER) AS year,
    CAST(strftime('%Y', date) AS INTEGER) / 10 * 10 AS decade,
    home_team,
    away_team,
    home_score,
    away_score,
    home_score - away_score AS goal_diff,
    tournament,
    CASE WHEN tournament = 'Friendly' THEN 'Friendly' ELSE 'Competitive' END AS match_type,
    neutral
FROM raw_results;
