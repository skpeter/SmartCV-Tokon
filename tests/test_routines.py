from __future__ import annotations

from game_harness import CommonTests, GameTestCase, frame


CHARACTER_SELECT = frame(
    [(point, (253, 114, 0)) for point in ((52, 82), (50, 100))]
    + [(point, (0, 180, 252)) for point in ((1830, 91), (1850, 110))]
    + [(point, (251, 242, 229)) for point in ((40, 40), (1880, 40))])
VERSUS = frame([((70, 930), (255, 105, 0)), ((1750, 930), (0, 165, 255))])
ROUND_START = frame(boxes=[
    ((240, 80, 262, 96), (252, 201, 0)), ((1670, 80, 1692, 96), (85, 254, 255))])
KO_GLYPH = [(point, (236, 222, 212)) for point in (
    (1099, 467), (720, 481), (811, 481), (1111, 508), (988, 520))]
CREAM_SIDES = [((200, 540), (233, 223, 212)), ((1740, 540), (233, 223, 212))]
KNOCKOUT = frame(KO_GLYPH)
CREAM_SCREEN = frame(KO_GLYPH + CREAM_SIDES)
P1_DOTS = ((824, 47), (785, 48), (747, 48))
P2_DOTS = ((1097, 48), (1134, 48), (1173, 48))


def score(p1, p2):
    dots = P1_DOTS[:p1] + P2_DOTS[:p2]
    return frame(boxes=[((x - 8, y - 8, x + 8, y + 8), (200, 150, 50)) for x, y in dots])


class TokonTests(CommonTests, GameTestCase):
    game = "tokon"

    def _start_match(self):
        self.poll(CHARACTER_SELECT)
        self.assertEqual(self.payload["state"], "character_select")
        self.poll(VERSUS)
        self.assertEqual(self.payload["state"], "loading")
        first, second = self.names.characters[:2]
        self.read_text.side_effect = [[first], [second]]
        self.poll(ROUND_START)
        self.read_text.side_effect = None
        self.assertEqual(self.payload["state"], "in_game")
        self.assertEqual([p["character"] for p in self.players], [first, second])

    def test_match_from_character_select_to_game_end(self):
        self._start_match()
        for wins in (1, 2, 3):
            self.poll(KNOCKOUT)
            self.poll(score(wins, 0))
            self.assertEqual(self.rounds(), [wins, 0])
            if wins < 3:
                self.clock += 15
                self.poll(ROUND_START)
                self.assertEqual(self.payload["round"], wins + 1)
        self.assertEqual(self.payload["state"], "game_end")

    def test_score_needs_a_knockout(self):
        self._start_match()
        self.poll(score(1, 0))
        self.assertEqual(self.rounds(), [0, 0])

    def test_cream_screen_is_not_a_knockout(self):
        self._start_match()
        self.poll(CREAM_SCREEN)
        self.poll(score(1, 0))
        self.assertEqual(self.rounds(), [0, 0])

    def test_failed_leader_ocr_stops_after_the_retry_limit(self):
        self.payload["state"] = "in_game"
        self.poll(frame(), times=20)
        self.assertEqual(self.read_text.call_count, 2 * self.routines.CHAR_OCR_MAX_TRIES)
