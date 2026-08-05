-- ============================================================================
-- RESEARCH QUESTION::
-- ============================================================================
-- How the relationship between the volume of applications and approval times 
-- in building permits in Toronto have evolved across the seasons of the years? 

-- ============================================================================
-- HYPOTHESIS TESTING:
-- ============================================================================
-- H₁: Volume-Approval Time Relationship
-- H₁₀: There is no significant relationship between application volume and approval times.
-- H₁₁: There is a significant positive relationship, such that higher volumes are associated 
--      with longer approval times.

-- H₂: Seasonal Moderation 
-- H₂₀: The volume-time relationship strength does not differ across seasons. 
-- H₂₁: The relationship is significantly stronger during peak construction seasons (Spring/Summer).

-- ============================================================================
-- PRIMARY DATA FOR HYPOTHESIS TESTING
-- ============================================================================

-- Summary
-- Summary.csv
-- ============================================================================
USE torontobuildingpermits;

SELECT 
    'Total of Permits' AS verification,
    COUNT(*) AS cantidad
FROM Permit

UNION ALL

SELECT 
    'Permits with application date',
    COUNT(*)
FROM Permit
WHERE application_date IS NOT NULL

UNION ALL

SELECT 
    'Permits with issued date',
    COUNT(*)
FROM Permit
WHERE issued_date IS NOT NULL

UNION ALL

SELECT 
    'Validation of permits',
    COUNT(*)
FROM Permit
WHERE application_date IS NOT NULL 
    AND issued_date IS NOT NULL
    AND issued_date >= application_date

UNION ALL

SELECT 
    'Older year',
    MIN(YEAR(application_date))
FROM Permit
WHERE application_date IS NOT NULL

UNION ALL

SELECT 
    'Recent year',
    MAX(YEAR(application_date))
FROM Permit
WHERE application_date IS NOT NULL;

-- Core Dataset for Statistical Testing
-- Extract all permits with processing times categorized by season

-- individual_permits.csv
-- ============================================================================
USE torontobuildingpermits;

SELECT 
	permit_num,
    p.application_date,
    p.issued_date,
    YEAR(p.application_date) AS Year,
    MONTH(p.application_date) AS Month,
    CASE 
        WHEN DATE_FORMAT(p.application_date, '%m%d') BETWEEN '0320' AND '0620' THEN 'SPRING'
        WHEN DATE_FORMAT(p.application_date, '%m%d') BETWEEN '0621' AND '0922' THEN 'SUMMER'
        WHEN DATE_FORMAT(p.application_date, '%m%d') BETWEEN '0923' AND '1220' THEN 'FALL'
        ELSE 'WINTER'
    END AS season,
    DATEDIFF(p.issued_date, p.application_date) AS approval_days,
    s.status_name
FROM Permit p
LEFT JOIN permit_status s ON p.status_id = s.status_id
ORDER BY p.application_date DESC;


-- volume_daily.csv
-- ============================================================================
USE torontobuildingpermits;
SELECT 
    YEAR(application_date) AS Year,
    MONTH(application_date) AS Month,
    DAY(application_date) AS Day,
    CASE 
        WHEN DATE_FORMAT(application_date, '%m%d') BETWEEN '0320' AND '0620' THEN 'SPRING'
		WHEN DATE_FORMAT(application_date, '%m%d') BETWEEN '0621' AND '0922' THEN 'SUMMER'
		WHEN DATE_FORMAT(application_date, '%m%d') BETWEEN '0923' AND '1220' THEN 'FALL'
		ELSE 'WINTER'
    END AS season,
    COUNT(*) AS volume,
    AVG(DATEDIFF(issued_date, application_date)) AS approval_days
FROM Permit
WHERE application_date IS NOT NULL 
    AND issued_date IS NOT NULL
    AND issued_date >= application_date
GROUP BY 
    YEAR(application_date),
    MONTH(application_date),
    DAY(application_date),
    season
ORDER BY 
    year,
    month,
    day;
    