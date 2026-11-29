import unittest
from scripts.scan_lingbot_historical_initial_inputs import missing_authorities


class MissingAuthoritiesTest(unittest.TestCase):
    def test_subtracts_only_exact_known_role(self):
        known = {'a.pt.gz': [dict(original_path='/old/a.pt.gz', original_sha256='one'),
                             dict(original_path='/other/a.pt.gz', original_sha256='two')]}
        report = {'request_files': [dict(original_path='/old/a.pt.gz', original_sha256='one')]}
        self.assertEqual(missing_authorities(known, report), {'a.pt.gz': [known['a.pt.gz'][1]]})

    def test_rejects_unknown_container_hash(self):
        with self.assertRaises(AssertionError):
            missing_authorities({'a.pt.gz': [dict(original_path='/old/a.pt.gz', original_sha256='one')]},
                                {'request_files': [dict(original_path='/old/a.pt.gz', original_sha256='changed')]})

    def test_keeps_unrecovered_containers(self):
        known = {'a.pt.gz': [dict(original_path='/old/a.pt.gz', original_sha256='one')]}
        self.assertEqual(missing_authorities(known, {'request_files': []}), known)


if __name__ == '__main__':
    unittest.main()
