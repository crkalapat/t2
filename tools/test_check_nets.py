import copy
import unittest

import check_nets


class NetChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schematic = check_nets.export()

    def setUp(self):
        self.nets = copy.deepcopy(self.schematic)

    def test_current_schematic(self):
        self.assertTrue(check_nets.regress(self.nets))
        self.assertTrue(check_nets.run_asserts(self.nets))

    def test_merged_power_rails(self):
        self.nets["+5V"].extend(self.nets.pop("+3V3"))
        self.assertFalse(check_nets.regress(self.nets))

    def test_bypassed_ce_resistor(self):
        self.nets["GND"].extend(self.nets.pop("/Audio_Out/ES_CE"))
        self.assertFalse(check_nets.run_asserts(self.nets))

    def test_extra_terminal_on_exact_net(self):
        node = next(n for n in self.nets["GND"] if n[:2] == ("R21", "2"))
        self.nets["GND"].remove(node)
        self.nets["AMP_EN"].append(node)
        self.assertFalse(check_nets.run_asserts(self.nets))


if __name__ == "__main__":
    unittest.main(buffer=True)
