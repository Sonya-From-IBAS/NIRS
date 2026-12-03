import json
import sys
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit_mysql_o13_isolation import FORMS, _prompt_screen, _trios
from check_mysql_study_validation_split import _record
from prepare_mysql_joint_split import HASH_TYPES, signatures


class O13IsolationTests(unittest.TestCase):
    def test_demonstration_is_compared_by_shape_even_with_new_ids_and_names(self):
        stored = "SELECT m.mass FROM measures AS m WHERE m.batch_id = 1"
        candidate = "SELECT x.rate FROM results AS x WHERE x.run_no = 35"
        keys = defaultdict(set, {k: {v} for k, v in zip(HASH_TYPES, signatures(candidate), strict=True)})
        def message(prefix, values):
            return {"role": "user", "content": prefix + "\n" + json.dumps(values)}
        spec = {"ordered_observation_ids": ["unknown-input"], "few_shot_observation_ids": ["unknown-demo"],
                "messages": [
                    message("Labeled training examples (not items to classify):", [
                        {"observation": {"id": "example1", "sql": stored, "context": {}}, "label": 0}]),
                    message("Classify these observations. Return only JSON.", [
                        {"id": "q001", "sql": "SELECT 1", "context": {}}])]}
        conn = Mock()
        conn.execute.return_value = [{"prompt": spec}]
        result = _prompt_screen(conn, keys)
        self.assertEqual(result["demonstrations"], dict(texts=1, sha=0, lex=0, shape=1))
        self.assertEqual(result["inputs"]["shape"], 0)
        spec["messages"].pop(0)
        with self.assertRaisesRegex(ValueError, "missing its input or demonstration"):
            _prompt_screen(conn, keys)

    def test_distinct_bindings_required_across_trios_and_one_sql_within_each(self):
        forms = json.loads(FORMS.read_bytes())
        events = []
        for form in forms["forms"]:
            for case in range(2):
                group = form["id"] + str(case)
                for position in range(3):
                    ref = dict(form=form["id"], level=form["difficulty"], pair=group)
                    raw = dict(dialect="mysql-8.4", application="test", operation="test",
                               template=form["sql"], sql=form["sql"].replace("?", str(case + 1)))
                    events.append(dict(id=group + "-" + str(position), input=raw, reference=ref))

        def check():
            return _trios(events, [_record(r, r["reference"]) for r in events], forms)

        self.assertEqual(check()["distinct_bound_sql"], 6)
        events[3]["input"]["sql"] = events[0]["input"]["sql"]
        with self.assertRaisesRegex(ValueError, "single bound SQL"):
            check()
        for row in events[4:6]:
            row["input"]["sql"] = events[0]["input"]["sql"]
        with self.assertRaisesRegex(ValueError, "no repeated bound SQL"):
            check()


if __name__ == "__main__":
    unittest.main()
