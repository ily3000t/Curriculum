import unittest
from curriculum.stage5ar7_late import matched


class JointStatus(unittest.TestCase):
    def test_separate_baselines_and_outcomes(self):
        data = matched(304, "AACC" * 25, "ACAC" * 25, "ACTE" * 25, "EAAC" * 25)
        self.assertEqual([x[k] for x, k in zip(data, ("EC", "CA", "TA", "AE"), strict=True)], [25] * 4)
        self.assertEqual([x["at175"] for x in data], ["neither", "original_only", "delayed_only", "both"])
