import unittest

from simulator.disk import DiskGeometry, DiskImage, Seek


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.disk = DiskGeometry()

    def test_address_boundaries(self):
        self.assertEqual(self.disk.capacity, 5_000_000)
        for address, track in [(0, 0), (499, 0), (500, 1), (4_999_999, 9999)]:
            self.assertEqual(self.disk.track_of(address), track)
        for address in (-1, 5_000_000, 1.5):
            with self.assertRaises(ValueError):
                self.disk.track_of(address)

    def test_routes(self):
        self.assertEqual(self.disk.seek(30, 35), Seek('direct', 2_500_000))
        self.assertEqual(self.disk.seek(8000, 6), Seek('first_edge', 13_000_000))
        self.assertEqual(self.disk.seek(100, 9996), Seek('last_edge', 11_500_000))
        self.assertEqual(self.disk.seek(20, 0), Seek('direct', 10_000_000))
        self.assertEqual(self.disk.seek(42, 42), Seek('direct', 0))

    def test_command_time(self):
        self.assertEqual(self.disk.sector_io_ns, 4_016_000)
        self.assertEqual(self.disk.command_time_ns(8, 4500), 4_516_000)
        slow = DiskGeometry(rpm=1500)
        self.assertEqual(slow.sector_io_ns, 20_080_000)

    def test_fractional_duration_rounds_up(self):
        disk = DiskGeometry(sectors_per_track=7, rpm=7000)
        self.assertEqual(disk.sector_io_ns, 5_510_205)

    def test_invalid_parameters(self):
        for kwargs in ({'tracks': 0}, {'rpm': -1}, {'step_ns': -1}, {'sector_size': 2.5}):
            with self.assertRaises(ValueError):
                DiskGeometry(**kwargs)
        with self.assertRaises(ValueError):
            self.disk.seek(10_000, 0)


class ImageTests(unittest.TestCase):
    def test_sector_storage(self):
        image = DiskImage(DiskGeometry(sector_size=4))
        self.assertEqual(image.read(7), b'\0' * 4)
        source = bytearray(b'abcd')
        image.write(7, source)
        source[0] = 0
        self.assertEqual(image.read(7), b'abcd')
        self.assertEqual(image.read(8), b'\0' * 4)
        image.write(7, b'\0' * 4)
        self.assertEqual(image.snapshot(), {})

    def test_full_sector_transfer(self):
        image = DiskImage(DiskGeometry(sector_size=4))
        with self.assertRaises(ValueError):
            image.write(0, b'abc')
        with self.assertRaises(ValueError):
            image.read(-1)
        with self.assertRaises(TypeError):
            image.write(0, 'abcd')


if __name__ == '__main__':
    unittest.main()
