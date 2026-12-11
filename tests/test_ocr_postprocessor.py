import unittest

from src.ocr.postprocessor import (
    CONFIRMED,
    ONE_LINE,
    TWO_LINE,
    UNCERTAIN,
    UNREAD,
    PlateVoter,
    clean_line,
    normalize_plate,
)


class NormalizePlateTest(unittest.TestCase):
    def check(self, lines, formatted, plate_type, corrections=()):
        plate = normalize_plate(lines)
        self.assertTrue(plate.is_valid, f"{lines} -> {plate}")
        self.assertEqual(plate.formatted, formatted)
        self.assertEqual(plate.plate_type, plate_type)
        self.assertEqual(plate.corrections, tuple(corrections))
        return plate

    def test_one_line_car_plates(self):
        self.check(["51F-617.12"], "51F-617.12", ONE_LINE)
        self.check(["51A-01204"], "51A-012.04", ONE_LINE)
        self.check(["51A 691.72"], "51A-691.72", ONE_LINE)
        self.check(["30A-1234"], "30A-1234", ONE_LINE)
        self.check(["51LD-123.45"], "51LD-123.45", ONE_LINE)

    def test_two_line_plates(self):
        plate = self.check(["59-C1", "162.74"], "59-C1 162.74", TWO_LINE)
        self.assertEqual((plate.compact, plate.line_break), ("59C116274", 4))
        self.check(["60·B3", "378.46"], "60-B3 378.46", TWO_LINE)
        self.check(["29-MĐ1", "123.45"], "29-MD1 123.45", TWO_LINE)
        self.check(["51F", "617.12"], "51F-617.12", TWO_LINE)
        self.check(["59-X2", "1234"], "59-X2 1234", TWO_LINE)

    def test_raw_text_is_kept(self):
        plate = normalize_plate(["60�B3", "378.46"])
        self.assertEqual(plate.raw, "60�B3 / 378.46")
        self.assertEqual(plate.formatted, "60-B3 378.46")

    def test_look_alike_corrections_are_recorded(self):
        self.check(["516-01440"], "51G-014.40", ONE_LINE, ["6->G@2"])
        self.check(["5IF-6O7.12"], "51F-607.12", ONE_LINE, ["I->1@1", "O->0@4"])
        self.check(["59-C1", "1B2.74"], "59-C1 182.74", TWO_LINE, ["B->8@5"])

    def test_corrections_can_be_disabled(self):
        self.assertFalse(normalize_plate(["516-01440"], allow_corrections=False).is_valid)

    def test_invalid_reads_are_not_forced(self):
        for lines in (["WHOOP"], ["LOL NOOB"], ["V12"], ["002CD 1 ABH"], [""], [], ["51F-12"],
                      ["51W-617.12"],           # W is not a series letter and has no look-alike rule
                      ["05F-617.12"],           # province code below 11
                      ["51F-617.123"]):         # too many digits
            plate = normalize_plate(lines)
            self.assertFalse(plate.is_valid, lines)
            self.assertIsNone(plate.formatted)

    def test_clean_line(self):
        self.assertEqual(clean_line(" 29-mđ1. "), "29MD1")


def read(text_lines, conf=0.9):
    return normalize_plate(text_lines), conf


class PlateVoterTest(unittest.TestCase):
    def test_majority_wins_and_is_confirmed(self):
        voter = PlateVoter(minimum_observations=3, minimum_confidence=0.5)
        for lines in (["51F-617.12"], ["51F-617.12"], ["51F-611.12"], ["51F-617.12"]):
            voter.add(1, *read(lines))
        result = voter.result(1)
        self.assertEqual((result.status, result.text, result.observations), (CONFIRMED, "51F-617.12", 4))
        self.assertGreater(result.confidence, 0.8)

    def test_character_vote_fixes_errors_in_different_positions(self):
        voter = PlateVoter(minimum_observations=3)
        for lines in (["51F-617.12"], ["51E-617.12"], ["51F-617.72"], ["51F-647.12"]):
            voter.add(1, *read(lines))
        self.assertEqual(voter.result(1).text, "51F-617.12")  # no single read was all-correct except the first

    def test_too_few_reads_is_uncertain(self):
        voter = PlateVoter(minimum_observations=3)
        voter.add(1, *read(["51F-617.12"]))
        voter.add(1, *read(["51F-617.12"]))
        result = voter.result(1)
        self.assertEqual((result.status, result.text), (UNCERTAIN, "51F-617.12"))

    def test_low_confidence_is_uncertain(self):
        voter = PlateVoter(minimum_observations=1, minimum_confidence=0.5)
        voter.add(1, *read(["51F-617.12"], conf=0.3))
        self.assertEqual(voter.result(1).status, UNCERTAIN)

    def test_only_invalid_reads(self):
        voter = PlateVoter()
        voter.add(1, *read(["WHOOP"], conf=0.99))
        result = voter.result(1)
        self.assertEqual((result.status, result.text, result.raw, result.total_reads), (UNCERTAIN, None, "WHOOP", 1))

    def test_no_reads_is_unread(self):
        self.assertEqual(PlateVoter().result(42).status, UNREAD)

    def test_two_line_consensus_keeps_layout(self):
        voter = PlateVoter(minimum_observations=3)
        for lines in (["59-C1", "162.74"], ["59-C1", "162.74"], ["59-C1", "162.14"]):
            voter.add(1, *read(lines))
        self.assertEqual(voter.result(1).text, "59-C1 162.74")

    def test_different_layouts_are_not_mixed(self):
        voter = PlateVoter(minimum_observations=2)
        for lines in (["59-C1", "162.74"], ["59-C1", "162.74"], ["51F-617.12"]):
            voter.add(1, *read(lines))
        self.assertEqual(voter.result(1).text, "59-C1 162.74")

    def test_maximum_observations_and_saturation(self):
        voter = PlateVoter(minimum_observations=1, maximum_observations=3)
        for conf in (0.6, 0.9, 0.95, 0.99):
            voter.add(1, *read(["51F-617.12"], conf=conf))
        self.assertTrue(voter.is_saturated(1))
        self.assertEqual(voter.result(1).observations, 3)

    def test_voting_disabled_uses_best_single_read(self):
        voter = PlateVoter(enabled=False, minimum_confidence=0.5)
        voter.add(1, *read(["51F-611.12"], conf=0.6))
        voter.add(1, *read(["51F-617.12"], conf=0.95))
        voter.add(1, *read(["51F-611.12"], conf=0.7))
        result = voter.result(1)
        self.assertEqual((result.text, result.status, result.observations), ("51F-617.12", CONFIRMED, 1))

    def test_forget(self):
        voter = PlateVoter()
        voter.add(1, *read(["51F-617.12"]))
        voter.forget(1)
        self.assertEqual(voter.result(1).status, UNREAD)


if __name__ == "__main__":
    unittest.main()
