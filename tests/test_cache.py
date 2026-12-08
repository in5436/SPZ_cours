import unittest

from simulator.cache import LFUCache
from simulator.disk import DiskGeometry, DiskImage


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.geometry = DiskGeometry(tracks=20, sectors_per_track=8, sector_size=8)
        self.cache = LFUCache(self.geometry, capacity=4, left_limit=1, middle_limit=1)
        self.disk = DiskImage(self.geometry)

    def access(self, sector, pid=0):
        action = self.cache.acquire(pid, sector)
        if action.kind == 'read':
            self.cache.complete_read(action.slot, self.disk.read(sector))
        elif action.kind == 'writeback':
            self.disk.write(action.sector, self.cache.write_data(action.slot))
            action = self.cache.complete_write(action.slot)
            self.cache.complete_read(action.slot, self.disk.read(sector))
        else:
            self.assertEqual(action.kind, 'ready')
        return self.cache.read(action.slot, pid, 0, 1)

    def test_invalid_limits(self):
        for limits in [(2, 1, 1), (4, 0, 1), (4, 1, -1)]:
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                LFUCache(self.geometry, *limits)

    def test_migration_and_frequency(self):
        for sector in [6, 9, 12, 15]:
            self.access(sector)
        self.assertEqual(self.cache.segments(), ((15,), (12,), (9, 6)))
        self.access(15)
        self.assertEqual(self.cache.frequencies()[15], 1)
        self.access(12)
        self.assertEqual(self.cache.segments(), ((12,), (15,), (9, 6)))
        self.assertEqual(self.cache.frequencies()[12], 2)
        self.access(6)
        self.assertEqual(self.cache.segments(), ((6,), (12,), (15, 9)))
        self.assertEqual(self.cache.frequencies()[6], 2)

    def test_equal_frequency_evicts_oldest(self):
        for sector in [2, 3, 4, 5, 6]:
            self.access(sector)
        self.assertEqual(self.cache.segments(), ((6,), (5,), (4, 3)))
        self.assertNotIn(2, self.cache.frequencies())

    def test_frequency_precedes_recency(self):
        for sector in [2, 3, 2, 4, 5, 6]:
            self.access(sector)
        self.assertEqual(self.cache.segments(), ((6,), (5,), (4, 2)))
        self.access(7)
        self.assertEqual(self.cache.segments(), ((7,), (6,), (5, 2)))
        self.assertEqual(self.cache.frequencies()[2], 2)

    def test_pending_read_and_reservations(self):
        first = self.cache.acquire(5, 8)
        second = self.cache.acquire(2, 8)
        self.assertEqual((second.kind, second.slot), ('pending', first.slot))
        self.assertEqual(self.cache.complete_read(first.slot, b'abcdefgh'), (2, 5))
        self.assertEqual(self.cache.read(first.slot, 5, 1, 3), b'bcd')
        for sector in [9, 10, 11, 12]:
            self.access(sector)
        self.assertIn(8, self.cache.frequencies())
        self.assertEqual(self.cache.read(first.slot, 2, 6, 2), b'gh')

    def test_all_slots_busy(self):
        actions = [self.cache.acquire(pid, pid) for pid in range(4)]
        self.assertTrue(all(a.kind == 'read' for a in actions))
        self.assertEqual(self.cache.acquire(9, 9).kind, 'wait')
        for pid, action in enumerate(actions):
            self.cache.complete_read(action.slot, bytes(8))
            self.cache.read(action.slot, pid, 0, 1)
        self.assertEqual(self.cache.acquire(9, 9).kind, 'read')

    def test_dirty_eviction_preserves_data_and_orders_io(self):
        self.disk.write(1, b'ABCDEFGH')
        action = self.cache.acquire(0, 1)
        self.cache.complete_read(action.slot, self.disk.read(1))
        self.cache.write(action.slot, 0, 2, b'xy')
        for sector in [2, 3, 4]:
            self.access(sector)
        action = self.cache.acquire(7, 5)
        self.assertEqual((action.kind, action.sector), ('writeback', 1))
        self.assertEqual(self.cache.acquire(8, 1).kind, 'wait')
        self.assertEqual(self.cache.acquire(9, 5).kind, 'pending')
        self.disk.write(1, self.cache.write_data(action.slot))
        read = self.cache.complete_write(action.slot)
        self.assertEqual((read.kind, read.sector), ('read', 5))
        self.assertEqual(self.cache.complete_read(read.slot, self.disk.read(5)), (7, 9))
        self.assertEqual(self.disk.read(1), b'ABxyEFGH')
        self.assertEqual(self.cache.read(read.slot, 7, 0, 2), b'\0\0')
        self.assertEqual(self.cache.read(read.slot, 9, 0, 2), b'\0\0')

    def test_read_after_write_and_flush(self):
        a = self.cache.acquire(0, 10)
        self.cache.complete_read(a.slot, b'12345678')
        self.cache.write(a.slot, 0, 3, b'zz')
        b = self.cache.acquire(1, 10)
        self.assertEqual(self.cache.read(b.slot, 1, 1, 6), b'23zz67')
        flush = self.cache.flush_one()
        self.assertEqual(self.cache.write_data(flush.slot), b'123zz678')
        self.disk.write(flush.sector, self.cache.write_data(flush.slot))
        self.assertIsNone(self.cache.complete_write(flush.slot))
        self.assertIsNone(self.cache.flush_one())
        self.assertEqual(self.disk.read(10), b'123zz678')

    def test_invalid_access_keeps_reservation(self):
        a = self.cache.acquire(0, 0)
        with self.assertRaises(RuntimeError):
            self.cache.read(a.slot, 0, 0, 1)
        self.cache.complete_read(a.slot, b'abcdefgh')
        with self.assertRaises(ValueError):
            self.cache.read(a.slot, 0, 0, 8)
        with self.assertRaises(ValueError):
            self.cache.write(a.slot, 0, 7, b'xy')
        self.assertEqual(self.cache.read(a.slot, 0, 7, 1), b'h')
        with self.assertRaises(RuntimeError):
            self.cache.read(a.slot, 0, 0, 1)

    def test_loaded_buffer_enters_left_segment(self):
        action = self.cache.acquire(0, 6)

        self.assertEqual(self.cache.segments(), ((), (), ()))

        self.cache.complete_read(action.slot, b'abcdefgh')

        self.assertEqual(self.cache.segments(), ((6,), (), ()))
        self.assertEqual(self.cache.frequencies()[6], 1)

        self.cache.check_invariants()

        self.assertEqual(
            self.cache.read(action.slot, 0, 0, 2), b'ab'
        )
        self.assertEqual(self.cache.frequencies()[6], 1)

        self.cache.check_invariants()

    def test_delayed_first_access_does_not_increase_frequency(self):
        first = self.cache.acquire(0, 6)
        self.cache.complete_read(first.slot, bytes(8))

        second = self.cache.acquire(1, 9)
        self.cache.complete_read(second.slot, bytes(8))

        self.assertEqual(self.cache.segments(), ((9,), (6,), ()))

        self.cache.read(first.slot, 0, 0, 1)

        self.assertEqual(self.cache.frequencies()[6], 1)
        self.assertEqual(self.cache.segments(), ((9,), (6,), ()))

        hit = self.cache.acquire(2, 6)
        self.assertEqual(hit.kind, 'ready')

        self.cache.read(hit.slot, 2, 0, 1)

        self.assertEqual(self.cache.frequencies()[6], 2)
        self.assertEqual(self.cache.segments(), ((6,), (9,), ()))

        self.cache.read(second.slot, 1, 0, 1)
        self.cache.check_invariants()

    def test_completed_reads_allow_cache_replacement(self):
        self.access(6)
        self.access(9)

        first = self.cache.acquire(3, 12)
        second = self.cache.acquire(4, 15)

        self.cache.complete_read(first.slot, bytes(8))
        self.cache.complete_read(second.slot, bytes(8))

        self.assertEqual(
            self.cache.segments(), ((15,), (12,), (9, 6))
        )

        self.cache.check_invariants()

        replacement = self.cache.acquire(7, 18)

        self.assertEqual(replacement.kind, 'read')
        self.assertNotIn(6, self.cache.frequencies())
        self.assertIn(12, self.cache.frequencies())
        self.assertIn(15, self.cache.frequencies())

        self.cache.complete_read(replacement.slot, bytes(8))
        self.cache.check_invariants()

        self.cache.read(first.slot, 3, 0, 1)
        self.cache.read(second.slot, 4, 0, 1)
        self.cache.read(replacement.slot, 7, 0, 1)

        self.cache.check_invariants()


if __name__ == '__main__':
    unittest.main()
