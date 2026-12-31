-- Simple average against fair average, side by side, for each decade since 1960.
WITH simple AS (
    SELECT
        decade,
        COUNT(*) AS home_matches,
        ROUND(100.0 * AVG(goal_diff > 0), 1) AS home_win_pct,
        AVG(goal_diff) AS simple_goals
    FROM matches
    WHERE neutral = 0
    GROUP BY decade
),
fair AS (
    SELECT
        decade,
        COUNT(*) AS return_fixtures,
        AVG(home_advantage_goals) AS fair_goals
    FROM return_fixtures
    GROUP BY decade
)
SELECT
    decade,
    home_matches,
    home_win_pct,
    ROUND(simple_goals, 3) AS simple_goals,
    return_fixtures,
    ROUND(fair_goals, 3) AS fair_goals,
    ROUND(fair_goals - LAG(fair_goals) OVER (ORDER BY decade), 3) AS change_from_previous_decade
FROM simple
JOIN fair USING (decade)
WHERE decade >= 1960
ORDER BY decade;
