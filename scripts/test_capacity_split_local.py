"""Capacity must consume the same frozen diagnostic companions as replay."""
import copy
import unittest
from scripts.probe_model_large_batches_v2 import capacity_companion_rows
from scripts.run_model_replay_invariance import split_local_companion_rows

class CapacitySplitLocalTest(unittest.TestCase):
    def setUp(self):
        self.rows=[]
        for task in range(20):
            for episode,split in enumerate(['diagnostic','heldout']):
                for frame in range(2):
                    self.rows.append(dict(replay_index=len(self.rows),task=task,episode_id=episode,observation_index=frame,split=split))
        self.target=self.rows[0]
        selected=split_local_companion_rows(self.rows,self.target,0,31)
        self.target['companion_replay_indices']=[r['replay_index'] for r in selected]
        self.manifest=dict(observations=self.rows,companion_schedule=dict(version='split_local_unrelated_observations_v1'))

    def test_b16_and_b32_use_frozen_prefix_without_heldout_reads(self):
        for size in [16,32]:
            chosen=capacity_companion_rows(self.manifest,self.target,size)
            self.assertEqual([r['replay_index'] for r in chosen],self.target['companion_replay_indices'][:size-1])
            self.assertTrue(all(r['split']=='diagnostic' and (r['task'],r['episode_id'])!=(self.target['task'],self.target['episode_id']) for r in chosen))

    def test_rejects_changed_frozen_companion_order(self):
        target=copy.deepcopy(self.target)
        target['companion_replay_indices'][:2]=reversed(target['companion_replay_indices'][:2])
        with self.assertRaisesRegex(ValueError,'frozen companion schedule'):
            capacity_companion_rows(self.manifest,target,16)

if __name__=='__main__':unittest.main()
