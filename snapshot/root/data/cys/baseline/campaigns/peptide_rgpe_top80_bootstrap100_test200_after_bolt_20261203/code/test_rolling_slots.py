"""A resize must never admit a task onto a draining task's CPU group."""
import unittest
from dispatch import free_slot, admission_floor


class RollingSlotsTests(unittest.TestCase):
    def test_controller_reserve_preserves_all_projected_worker_growth(self):
        cfg=dict(reserve_memory_gib=16,per_worker_growth_gib=6)
        self.assertEqual(admission_floor({},cfg,12*2**30),34*2**30)
        self.assertEqual(admission_floor(dict(reserve_memory_gib=8),cfg,12*2**30),26*2**30)

    def test_old_four_core_groups_block_both_new_two_core_slots(self):
        cpus=list(range(32));groups={cpu:list(range(64))[i::32] for i,cpu in enumerate(cpus)}
        records=[dict(cpu=i,cpus=list(range(64))[i::16]) for i in range(16)]
        self.assertIsNone(free_slot(cpus,groups,records))
        records.pop(3)
        first=free_slot(cpus,groups,records)
        self.assertEqual(first,3)
        records.append(dict(cpu=first,cpus=groups[first]))
        self.assertEqual(free_slot(cpus,groups,records),19)

    def test_single_core_legacy_record_is_still_exclusive(self):
        self.assertEqual(free_slot([0,1],{0:[0,2],1:[1,3]},[dict(cpu=2)]),1)

    def test_controller_resize_waits_for_overlapping_old_groups(self):
        cpus=list(range(2,8));allocated=list(range(2,32))
        groups={cpu:allocated[i::6] for i,cpu in enumerate(cpus)}
        old=[dict(cpu=i,cpus=list(range(4,32))[i-4::4]) for i in range(4,8)]
        self.assertIsNone(free_slot(cpus,groups,old))
        self.assertEqual(free_slot(cpus,groups,[]),2)


if __name__=='__main__':unittest.main()
