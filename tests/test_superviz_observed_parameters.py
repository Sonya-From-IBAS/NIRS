import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from superviz_observed_parameters import recover_parameters


class ObservationOnlyParameterTests(unittest.TestCase):
    def test_scalars_quotes_configured_affixes_and_null(self):
        actual = """SELECT -123, "left-Ann O'Neil-right", NULL"""
        template = "SELECT {x}, 'left-{name}-right', {note}"
        row = recover_parameters(actual,template,{"name":"text"})
        self.assertEqual(row["status"],"complete")
        self.assertEqual(row["values"],["-123","Ann O'Neil",None])
        self.assertEqual(row["parameter_contract"],[
            {"name":"x","type":None},{"name":"name","type":"text"},{"name":"note","type":None}])
        self.assertEqual(row["slot_status"][-1],"observed_null")
        self.assertFalse(row["supplied"])
        self.assertEqual(row["origin"],"recovered_from_sql")

    def test_incomplete_prefix_and_unknown_values(self):
        template = "SELECT a FROM books WHERE a={a} AND b={b}"
        row = recover_parameters("SELECT a FROM books WHERE a=0 AND b=4 + 8",template)
        self.assertEqual((row["status"],row["values"],row["shape_matches"]),("partial",["0",None],False))
        self.assertEqual(row["slot_status"][1],"unresolved_boundary")
        for sample in ["SELECT a FROM books WHERE a=0 + 1", "SELECT a FROM shelves"]:
            self.assertEqual(recover_parameters(sample,template)["values"],[None,None])

    def test_ambiguity_mode_and_unavailable(self):
        self.assertEqual(recover_parameters("SELECT 'A-B-C'", "SELECT '{a}-{b}'")["slot_status"],
                         ["ambiguous_literal","ambiguous_literal"])
        observed = recover_parameters("SELECT 'Ann', 'Jane'", "SELECT '{a}', '{a}'")
        self.assertEqual(observed["values"],[None,None])
        self.assertEqual(observed["status"],"unresolved")
        self.assertEqual(recover_parameters("SELECT 'x'", "SELECT '{conditions}'")["shape_matches"],None)
        self.assertEqual(recover_parameters("SELECT 1",None)["origin"],"unavailable")
        self.assertEqual(recover_parameters("SELECT 1", "SELECT 1 /* {note} */")["status"],"no_parameters")
        self.assertEqual(recover_parameters("SELECT 'hidden\\0byte'", "SELECT '{x}'")["values"],[None])

    def test_named_geometry_contract(self):
        actual = "SELECT ST_GeomFromText('POINT(5 7)', 4326)"
        self.assertEqual(recover_parameters(actual, "SELECT {point}")["values"],[None])
        row = recover_parameters(actual, "SELECT {point}", {"point":"geometry_constructor"})
        self.assertEqual((row["status"],row["slot_status"]),("complete",["observed_geometry_expression"]))


if __name__=="__main__":
    unittest.main()
