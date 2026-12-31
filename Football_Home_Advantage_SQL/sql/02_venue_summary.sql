-- The simple view: how often does the first-named team win, at home and at neutral venues?
SELECT
    CASE neutral WHEN 1 THEN 'Neutral venue' ELSE 'Home venue' END AS venue,
    COUNT(*) AS matches,
    ROUND(100.0 * AVG(goal_diff > 0), 1) AS first_team_win_pct,
    ROUND(100.0 * AVG(goal_diff = 0), 1) AS draw_pct,
    ROUND(100.0 * AVG(goal_diff < 0), 1) AS second_team_win_pct,
    ROUND(AVG(goal_diff), 3) AS avg_goal_diff
FROM matches
GROUP BY neutral
ORDER BY neutral;
