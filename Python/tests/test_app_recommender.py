import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

import app  # noqa: E402
from ai_server import get_all_cards, get_card_star_map  # noqa: E402


class AppRecommenderRuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = [
            c for c in get_all_cards()
            if c.base_up + c.base_right + c.base_down + c.base_left > 0
        ]
        cls.owned_ids = [c.card_id for c in cls.cards]
        cls.card_map = {c.card_id: c for c in cls.cards}
        cls.star_map = get_card_star_map()

    def test_reverse_chaos_recommends_low_stat_cards_for_seika(self):
        res = app.recommend_decks(
            self.owned_ids,
            [107, 106, 117, 18, 15, 14, 17],
            rules=['逆转', '混乱'],
            top_n=1,
        )
        deck_ids = [c['id'] for c in res['best']['deck']]
        self.assertEqual(len(deck_ids), 5)
        avg_edge_sum = sum(
            self.card_map[cid].base_up
            + self.card_map[cid].base_right
            + self.card_map[cid].base_down
            + self.card_map[cid].base_left
            for cid in deck_ids
        ) / 5.0
        # Under Reverse, optimal decks consist of low-sum 1-star cards (average sum ~12-15),
        # never high-stat 8/8/8/8 cards (~24-30).
        self.assertLessEqual(avg_edge_sum, 16.0, f'Reverse deck too high-stat: {deck_ids} (avg={avg_edge_sum})')

    def test_ace_killer_chaos_avoids_ace_heavy_traps_for_lewena(self):
        res = app.recommend_decks(
            self.owned_ids,
            [73, 70, 74, 52, 42, 40, 41],
            rules=['王牌杀手', '混乱'],
            top_n=1,
        )
        deck_ids = [c['id'] for c in res['best']['deck']]
        self.assertEqual(len(deck_ids), 5)
        # Under Ace Killer + Chaos, should prefer 9-heavy / balanced cards rather than stacking 10s.
        ten_edges = sum(
            sum(1 for v in (c.base_up, c.base_right, c.base_down, c.base_left) if v == 10)
            for c in (self.card_map[cid] for cid in deck_ids)
        )
        self.assertLessEqual(ten_edges, 1, f'Ace Killer deck carries too many 10s: {deck_ids}')

    def test_placeholder_zero_stat_cards_are_excluded(self):
        res = app.recommend_decks(
            self.owned_ids + [474, 475],
            [107, 106, 117, 18, 15],
            rules=['逆转', '混乱'],
            top_n=1,
        )
        deck_ids = [c['id'] for c in res['best']['deck']]
        self.assertNotIn(474, deck_ids)
        self.assertNotIn(475, deck_ids)


if __name__ == '__main__':
    unittest.main()
