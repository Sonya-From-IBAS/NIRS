import csv
import gzip
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from mysql_open_replays import DIRECTORY, FILENAME, historical_ids


class HistoricalReplayTests(unittest.TestCase):
    def test_exact_published_slices(self):
        adv=historical_ids("open_adventureworks")
        ohr=historical_ids("open_ohr")
        self.assertEqual((len(adv),len(ohr)),(4865,8454))
        self.assertTrue(adv.isdisjoint(ohr))
        with gzip.open(DIRECTORY/"source_roles.csv.gz","rt",encoding="utf-8",newline="") as stream:
            pools={"open_adventureworks":set(),"open_ohr":set()}
            for r in csv.DictReader(stream):
                if r["assigned_role"] in pools:
                    pools[r["assigned_role"]].add(r["id"])
        self.assertTrue(adv < pools["open_adventureworks"] and ohr < pools["open_ohr"])
        with self.assertRaises(ValueError):
            historical_ids("train")

    def test_substituted_id_fails_even_at_original_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            with gzip.open(DIRECTORY/FILENAME,"rt",encoding="utf-8",newline="") as source:
                reader=csv.reader(source)
                header=next(reader)
                rows=list(reader)
            rows[0][0]+="_substitute"
            with gzip.open(Path(tmp)/FILENAME,"wt",encoding="utf-8",newline="") as target:
                writer=csv.writer(target)
                writer.writerow(header)
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError,"IDs differ"):
                historical_ids("open_adventureworks",tmp)
