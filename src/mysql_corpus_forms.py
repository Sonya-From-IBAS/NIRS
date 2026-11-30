"""Published read-only report contracts for the synthetic MySQL 8.4 fixtures."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Form:
    name: str
    sql: str


# {lines} is a registered application view. It contains the directory keys and
# the lines of each dossier. {key} selects one dossier inside the same snapshot.
FORMS = {
    ("train", "easy"): [
        Form("active_lines", "SELECT r.line_no, r.units FROM {lines} r WHERE {key} AND r.active_flag = 1 ORDER BY r.line_no"),
        Form("latest_pair", "SELECT r.line_no, r.period_no, r.priority FROM {lines} r WHERE {key} ORDER BY r.period_no DESC, r.line_no LIMIT 2"),
        Form("nonzero_units", "SELECT r.line_no, r.section_no FROM {lines} r WHERE {key} AND r.units <> 0 ORDER BY r.units DESC"),
        Form("low_priority", "SELECT r.line_no FROM {lines} r WHERE {key} AND r.priority BETWEEN 1 AND 2 ORDER BY r.period_no, r.line_no"),
        Form("opening_line", "SELECT r.line_no, r.section_no, r.units FROM {lines} r WHERE {key} ORDER BY r.period_no, r.line_no LIMIT 1"),
        Form("section_periods", "SELECT DISTINCT r.section_no, r.period_no FROM {lines} r WHERE {key} ORDER BY r.section_no, r.period_no"),
    ],
    ("train", "medium"): [
        Form("section_totals", "SELECT r.section_no, SUM(r.units) AS total FROM {lines} r WHERE {key} GROUP BY r.section_no"),
        Form("period_span", "SELECT MIN(r.period_no) AS first_period, MAX(r.period_no) AS last_period FROM {lines} r WHERE {key}"),
        Form("active_by_period", "SELECT r.period_no, COUNT(*) AS line_count FROM {lines} r WHERE {key} AND r.active_flag = 1 GROUP BY r.period_no ORDER BY r.period_no"),
        Form("section_peak", "SELECT r.section_no, MAX(r.priority) AS peak, MIN(r.units) AS floor_units FROM {lines} r WHERE {key} GROUP BY r.section_no"),
        Form("coverage", "SELECT COUNT(DISTINCT r.section_no) AS sections, COUNT(DISTINCT r.period_no) AS periods FROM {lines} r WHERE {key}"),
        Form("positive_mean", "SELECT r.priority, AVG(r.units) AS mean_units FROM {lines} r WHERE {key} GROUP BY r.priority HAVING SUM(r.units) > 0"),
    ],
    ("train", "hard"): [
        Form("leaders", "WITH s AS (SELECT r.section_no, r.line_no, ROW_NUMBER() OVER (PARTITION BY r.section_no ORDER BY r.units DESC, r.line_no) AS pos FROM {lines} r WHERE {key}) SELECT section_no, line_no FROM s WHERE pos = 1"),
        Form("busiest_period", "WITH s AS (SELECT r.period_no, SUM(r.units) AS total FROM {lines} r WHERE {key} GROUP BY r.period_no) SELECT period_no, total FROM s WHERE total = (SELECT MAX(total) FROM s)"),
        Form("above_section_mean", "WITH s AS (SELECT r.line_no, r.units, AVG(r.units) OVER (PARTITION BY r.section_no) AS mean_units FROM {lines} r WHERE {key}) SELECT line_no FROM s WHERE units > mean_units"),
        Form("section_changes", "WITH s AS (SELECT r.line_no, r.units, LAG(r.units) OVER (PARTITION BY r.section_no ORDER BY r.period_no, r.line_no) AS previous_units FROM {lines} r WHERE {key}) SELECT line_no, units - previous_units AS delta FROM s WHERE previous_units IS NOT NULL"),
        Form("peak_priority_sections", "WITH s AS (SELECT r.section_no, MAX(r.priority) AS peak FROM {lines} r WHERE {key} GROUP BY r.section_no) SELECT peak, COUNT(*) AS sections FROM s GROUP BY peak"),
        Form("recent_totals", "WITH s AS (SELECT r.section_no, r.units, DENSE_RANK() OVER (ORDER BY r.period_no DESC) AS age_rank FROM {lines} r WHERE {key}) SELECT section_no, SUM(units) AS total FROM s WHERE age_rank <= 2 GROUP BY section_no"),
    ],
    ("validation", "easy"): [
        Form("recent_active", "SELECT r.period_no, r.line_no FROM {lines} r WHERE {key} AND r.active_flag = 1 ORDER BY r.period_no DESC, r.line_no DESC LIMIT 3"),
        Form("priority_kinds", "SELECT DISTINCT r.priority FROM {lines} r WHERE {key} AND r.units > 0 ORDER BY r.priority"),
        Form("period_window", "SELECT r.section_no, r.units, r.priority FROM {lines} r WHERE {key} AND r.period_no BETWEEN 2 AND 4 ORDER BY r.line_no"),
    ],
    ("validation", "medium"): [
        Form("priority_volume", "SELECT r.priority, SUM(r.units) AS volume, COUNT(*) AS lines_in_band FROM {lines} r WHERE {key} GROUP BY r.priority ORDER BY volume DESC"),
        Form("active_sections", "SELECT r.period_no, COUNT(DISTINCT r.section_no) AS width FROM {lines} r WHERE {key} AND r.active_flag = 1 GROUP BY r.period_no"),
        Form("range_by_section", "SELECT r.section_no, MAX(r.units) - MIN(r.units) AS spread FROM {lines} r WHERE {key} GROUP BY r.section_no ORDER BY spread DESC"),
    ],
    ("validation", "hard"): [
        Form("cumulative_volume", "WITH s AS (SELECT r.period_no, SUM(r.units) AS volume FROM {lines} r WHERE {key} GROUP BY r.period_no) SELECT period_no, SUM(volume) OVER (ORDER BY period_no) AS cumulative FROM s"),
        Form("top_two_per_band", "WITH s AS (SELECT r.priority, r.units, ROW_NUMBER() OVER (PARTITION BY r.priority ORDER BY r.units DESC, r.line_no) AS pos FROM {lines} r WHERE {key}) SELECT priority, SUM(units) AS volume FROM s WHERE pos <= 2 GROUP BY priority"),
        Form("section_envelopes", "WITH s AS (SELECT r.section_no, MIN(r.period_no) AS first_period, MAX(r.period_no) AS last_period FROM {lines} r WHERE {key} GROUP BY r.section_no) SELECT first_period, MAX(last_period) AS last_period FROM s GROUP BY first_period"),
    ],
    ("test", "easy"): [
        Form("pending_lines", "SELECT r.line_no, r.period_no, r.units, r.section_no FROM {lines} r WHERE {key} AND r.active_flag = 0 ORDER BY r.priority DESC, r.line_no"),
        Form("largest_active", "SELECT r.line_no, r.units FROM {lines} r WHERE {key} AND r.active_flag = 1 ORDER BY r.units DESC, r.line_no LIMIT 1"),
        Form("priority_calendar", "SELECT DISTINCT r.period_no, r.priority FROM {lines} r WHERE {key} AND r.active_flag = 1 ORDER BY r.period_no DESC, r.priority"),
    ],
    ("test", "medium"): [
        Form("period_peak", "SELECT r.period_no, MAX(r.units) AS maximum, SUM(r.active_flag) AS active_lines FROM {lines} r WHERE {key} GROUP BY r.period_no ORDER BY maximum DESC"),
        Form("cross_section_summary", "SELECT r.section_no, r.active_flag, COUNT(*) AS lines_in_state FROM {lines} r WHERE {key} GROUP BY r.section_no, r.active_flag"),
        Form("busy_sections", "SELECT r.section_no, COUNT(*) AS n FROM {lines} r WHERE {key} GROUP BY r.section_no HAVING COUNT(*) >= 2 ORDER BY n DESC, r.section_no"),
    ],
    ("test", "hard"): [
        Form("period_jumps", "WITH s AS (SELECT r.period_no, SUM(r.units) AS volume FROM {lines} r WHERE {key} GROUP BY r.period_no), t AS (SELECT period_no, volume, LAG(volume) OVER (ORDER BY period_no) AS prev FROM s) SELECT period_no, volume - prev AS change_in_volume FROM t WHERE prev IS NOT NULL"),
        Form("last_active_by_section", "WITH s AS (SELECT r.section_no, r.period_no, r.line_no, RANK() OVER (PARTITION BY r.section_no ORDER BY r.period_no DESC) AS peak FROM {lines} r WHERE {key} AND r.active_flag = 1) SELECT section_no, COUNT(*) AS last_active_count FROM s WHERE peak = 1 GROUP BY section_no"),
        Form("weighted_activity", "WITH s AS (SELECT r.section_no, SUM(r.units * r.active_flag) AS active_units, SUM(r.units) AS all_units FROM {lines} r WHERE {key} GROUP BY r.section_no) SELECT section_no, active_units / NULLIF(all_units, 0) AS share FROM s WHERE all_units > 0 ORDER BY share DESC, section_no"),
    ],
}

# Each lookup belongs to the ordinary application interface and may occur on
# either side of a policy pair. All fields are fixed INT database bindings.
KEYS = {
    "direct": ("business_value", "dossier_no"),
    "receipt": ("receipt_no",),
    "package_entry": ("package_no", "entry_no"),
    "edition": ("edition_no", "revision_no"),
    "roster": ("roster_no", "position_no"),
}
