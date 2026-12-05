import unittest

from src.data.sensor_catalog import parse_catalog


class SensorCatalogTests(unittest.TestCase):
    def setUp(self):
        names = [
            ("Air temperature", "K"), ("Process temperature", "K"),
            ("Rotational speed", "rpm"), ("Torque", "Nm"), ("Tool wear", "min"),
        ]
        rows = [f"<tr><td>{name}</td><td>Feature</td><td>Real</td><td></td><td>{unit}</td></tr>"
                for name, unit in names]
        self.html = "<table>" + "".join(rows) + "</table>"

    def test_extracts_reference_units(self):
        catalog = parse_catalog(self.html)
        self.assertEqual(len(catalog), 5)
        self.assertEqual(catalog["rot_speed_rpm"], ("Rotational speed", "Real", "rpm"))
        self.assertEqual(catalog["torque_nm"][2], "Nm")

    def test_rejects_incomplete_page(self):
        with self.assertRaisesRegex(ValueError, "tool_wear_min"):
            parse_catalog(self.html.replace("Tool wear", "Missing"))

