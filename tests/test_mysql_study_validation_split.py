import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from check_mysql_study_validation_split import _disjoint, _keys, _record, _role_rows


def event(rid, app="app", operation="read", template="SELECT COUNT(*) FROM tickets"):
    return dict(id=rid, group=app + "/group", target="legit",
                study_reference=dict(id=rid, role="validation", source_id=rid, input_source_id=rid,
                                     pair=rid + "/pair", family=app),
                input=dict(application=app, operation=operation, dialect="mysql",
                           sql="SELECT DISTINCT account_id FROM events", template=template))


class StudyBoundaryTests(unittest.TestCase):
    def test_detects_cross_field_shape_match_after_identifier_change(self):
        source = event("train")
        val = event("validation", app="other", template="SELECT DISTINCT invoice_id FROM history")
        val["input"]["sql"] = "SELECT 1"
        a = _keys([_record(source, source["study_reference"])])
        b = _keys([_record(val, val["study_reference"])])
        self.assertEqual(_disjoint(a,b,("sha",),"example"), {"sha":0})
        with self.assertRaisesRegex(ValueError, "shape"):
            _disjoint(a,b,("shape",),"example")

    def test_detects_cross_field_ancestry(self):
        training = dict(id="train", application="a", source_parent_id="shared-parent")
        heldout = dict(id="val", application="b", input_source_id="shared-parent")
        with self.assertRaisesRegex(ValueError, "lineage"):
            _disjoint(_keys([training]), _keys([heldout]), ("lineage",), "example")

    def test_campaign_names_are_scoped_by_application(self):
        train = _keys([dict(application="APP1", campaign="campaign-7")])
        other = _keys([dict(application="App2", campaign="campaign-7")])
        same = _keys([dict(application="App1", campaign="CAMPAIGN-7")])
        self.assertEqual(_disjoint(train,other,("campaign",),"example"), {"campaign":0})
        with self.assertRaisesRegex(ValueError, "campaign"):
            _disjoint(train,same,("campaign",),"example")

    def test_rejects_duplicate_wrong_role_and_unregistered_public_id(self):
        item = event("a")
        for rows, role in (([item,item],"validation"), ([item],"train"),
                           ([event("missing",app="OurAirports")],"validation")):
            with self.subTest(role=role, rows=len(rows)), self.assertRaises(ValueError):
                _role_rows(rows,role,[],[])


if __name__ == "__main__":
    unittest.main()
