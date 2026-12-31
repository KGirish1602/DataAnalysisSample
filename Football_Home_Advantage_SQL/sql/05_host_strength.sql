-- Are hosts stronger than their visitors? Ratings are from before each match.
SELECT
    m.decade,
    COUNT(*) AS home_matches,
    ROUND(AVG(r.home_rating - r.away_rating), 1) AS avg_host_rating_edge,
    ROUND(100.0 * AVG(r.home_rating > r.away_rating), 1) AS stronger_team_hosts_pct
FROM matches AS m
JOIN ratings AS r USING (match_id)
WHERE m.neutral = 0
  AND m.decade >= 1960
GROUP BY m.decade
ORDER BY m.decade;
