-- Add neighbouring-segment and whole-night context to every feature.
-- Every window is partitioned by subject and night, so none crosses nights.
--
-- RANGE counts in segment numbers, not rows: where a segment was dropped,
-- its neighbours are not treated as adjacent. ROWS or LAG/LEAD would do so.
CREATE OR REPLACE TABLE context AS
SELECT
    subject,
    night,
    segment,
    stage,
    COLUMNS('^(fpz|pz|eog|emg)_'),

    -- Previous and next segment; the segment's own value where there is none.
    coalesce(
        any_value(COLUMNS('^(fpz|pz|eog|emg)_.*')) OVER previous,
        COLUMNS('^(fpz|pz|eog|emg)_.*')
    ) AS '\0_prev',
    coalesce(
        any_value(COLUMNS('^(fpz|pz|eog|emg)_.*')) OVER following_one,
        COLUMNS('^(fpz|pz|eog|emg)_.*')
    ) AS '\0_next',

    -- Centred rolling means over whichever neighbours exist.
    avg(COLUMNS('^(fpz|pz|eog|emg)_.*')) OVER three AS '\0_mean3',
    avg(COLUMNS('^(fpz|pz|eog|emg)_.*')) OVER five AS '\0_mean5',

    -- Position within the person's own night. No ORDER BY: the whole night.
    (COLUMNS('^(fpz|pz|eog|emg)_.*') - avg(COLUMNS('^(fpz|pz|eog|emg)_.*')) OVER whole_night)
        / stddev_pop(COLUMNS('^(fpz|pz|eog|emg)_.*')) OVER whole_night AS '\0_z'
FROM features
WINDOW
    whole_night AS (PARTITION BY subject, night),
    previous AS (PARTITION BY subject, night ORDER BY segment
                 RANGE BETWEEN 1 PRECEDING AND 1 PRECEDING),
    following_one AS (PARTITION BY subject, night ORDER BY segment
                      RANGE BETWEEN 1 FOLLOWING AND 1 FOLLOWING),
    three AS (PARTITION BY subject, night ORDER BY segment
              RANGE BETWEEN 1 PRECEDING AND 1 FOLLOWING),
    five AS (PARTITION BY subject, night ORDER BY segment
             RANGE BETWEEN 2 PRECEDING AND 2 FOLLOWING)
ORDER BY subject, night, segment;
