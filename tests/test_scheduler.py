import unittest

from simulator.disk import DiskGeometry
from simulator.scheduler import FIFO, LOOK, NLOOK, IORequest


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.g = DiskGeometry(tracks=100, sectors_per_track=10, step_ns=10, edge_ns=20)

    def submit(self, scheduler, addresses):
        for number, address in enumerate(addresses):
            scheduler.submit(IORequest(number, address, 'read'))

    def drain(self, scheduler, head):
        addresses = []
        while len(scheduler):
            request = scheduler.take(head)
            addresses.append(request.sector)
            head = self.g.track_of(request.sector)
        self.assertIsNone(scheduler.take(head))
        return addresses

    def test_fifo_arrival_order(self):
        fifo = FIFO(self.g)
        self.submit(fifo, [555, 1, 490, 555, 20])
        self.assertEqual(self.drain(fifo, 40), [555, 1, 490, 555, 20])

    def test_look_forward_and_restart(self):
        look = LOOK(self.g)
        self.submit(look, [435, 390, 460, 420])
        self.assertEqual(self.drain(look, 41), [420, 435, 460, 390])

    def test_look_uses_edge_route(self):
        look = LOOK(self.g)
        self.submit(look, [805, 760, 4, 755])
        self.assertEqual(self.drain(look, 80), [805, 4, 755, 760])

    def test_look_descending_after_endpoint_choice(self):
        look = LOOK(self.g)
        self.submit(look, [707, 685, 680, 420])
        self.assertEqual(self.drain(look, 70), [707, 685, 680, 420])
        self.assertEqual(look.direction, -1)

    def test_look_track_limit(self):
        look = LOOK(self.g, track_limit=2)
        self.submit(look, [311, 312, 313, 320, 314])
        self.assertEqual(self.drain(look, 31), [311, 312, 320, 313, 314])

    def test_look_only_one_track(self):
        look = LOOK(self.g, track_limit=1)
        self.submit(look, [51, 53, 52])
        self.assertEqual(self.drain(look, 5), [51, 52, 53])

    def test_look_tie_chooses_lower_endpoint(self):
        look = LOOK(self.g)
        self.submit(look, [15, 12])
        self.assertEqual(self.drain(look, 90), [12, 15])

    def test_nlook_batch_wrap_and_next_head(self):
        nlook = NLOOK(self.g, batch_size=3)
        self.submit(nlook, [350, 80, 420, 700, 360, 20])
        self.assertEqual(self.drain(nlook, 30), [350, 420, 80, 360, 700, 20])

    def test_nlook_full_batch_not_refilled(self):
        nlook = NLOOK(self.g, batch_size=2)
        self.submit(nlook, [100, 900])
        self.assertEqual(nlook.take(0).sector, 100)
        nlook.submit(IORequest(2, 200, 'write'))
        self.assertEqual(self.drain(nlook, 10), [900, 200])

    def test_nlook_partial_batch_accepts_requests(self):
        nlook = NLOOK(self.g, batch_size=3)
        self.submit(nlook, [100, 900])
        self.assertEqual(nlook.take(0).sector, 100)
        nlook.submit(IORequest(2, 200, 'write'))
        nlook.submit(IORequest(3, 300, 'read'))
        self.assertEqual(self.drain(nlook, 10), [200, 900, 300])

    def test_nlook_batch_size_one(self):
        nlook = NLOOK(self.g, batch_size=1)
        self.submit(nlook, [900, 100, 400])
        self.assertEqual(self.drain(nlook, 0), [900, 100, 400])

    def test_equal_addresses_keep_arrival_order(self):
        for scheduler in (FIFO(self.g), LOOK(self.g), NLOOK(self.g)):
            scheduler.submit(IORequest(9, 221, 'write'))
            scheduler.submit(IORequest(2, 221, 'read'))
            self.assertEqual(scheduler.take(22).number, 9)
            self.assertEqual(scheduler.take(22).number, 2)

    def test_invalid_inputs(self):
        for scheduler in (FIFO(self.g), LOOK(self.g), NLOOK(self.g)):
            with self.assertRaises(ValueError):
                scheduler.submit(IORequest(0, 1000, 'read'))
        with self.assertRaises(ValueError):
            LOOK(self.g, 0)
        with self.assertRaises(ValueError):
            NLOOK(self.g, 0)
        with self.assertRaises(ValueError):
            IORequest(0, 100, 'delete')


if __name__ == '__main__':
    unittest.main()
